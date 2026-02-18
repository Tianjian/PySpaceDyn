"""Standard RL environments for space robots."""

import numpy as np
from typing import Tuple, Optional, Dict
from .env import SpaceDynEnv, ContinuousActionMixin, RewardShapingMixin
from spacedyn import ModelParameters, SpaceDynState, Dynamics, CoordinateTransforms
from spacedyn.models import create_simple_spacecraft_model


class AttitudeControlEnv(SpaceDynEnv, ContinuousActionMixin, RewardShapingMixin):
    """Spacecraft attitude control environment.

    Task: Control spacecraft to reach target orientation using thrusters.

    Observation: [quaternion (4), angular_velocity (3), target_quaternion (4)]
    Action: [torque_x, torque_y, torque_z] (body frame)
    """

    def __init__(
        self,
        max_torque: float = 1.0,
        max_angular_velocity: float = 1.0,
        dt: float = 0.01,
        max_steps: int = 500,
        reward_type: str = 'quadratic',
        target_distance_threshold: float = 0.1
    ):
        """Initialize attitude control environment.

        Args:
            max_torque: Maximum control torque
            max_angular_velocity: Maximum angular velocity
            dt: Simulation time step
            max_steps: Maximum episode length
            reward_type: 'quadratic', 'l2', or 'sparse'
            target_distance_threshold: Success threshold (quaternion distance)
        """
        # Create spacecraft model
        self.model = create_simple_spacecraft_model()

        # Observation space: [q(4), omega(3), q_target(4)]
        obs_dim = 4 + 3 + 4
        observation_space = ('Box', obs_dim, -np.inf, np.inf)

        # Action space: [torque_x, torque_y, torque_z]
        action_dim = 3
        action_space = ('Box', action_dim, -max_torque, max_torque)

        # Initialize base class
        super().__init__(
            model_parameters=self.model,
            observation_space=observation_space,
            action_space=action_space,
            dt=dt,
            max_steps=max_steps,
            reward_scale=1.0
        )

        # Environment parameters
        self.max_torque = max_torque
        self.max_angular_velocity = max_angular_velocity
        self.reward_type = reward_type
        self.target_distance_threshold = target_distance_threshold

        # State
        self.current_quat = np.array([1.0, 0.0, 0.0, 0.0])  # Identity quaternion
        self.current_omega = np.zeros(3)
        self.target_quat = np.array([1.0, 0.0, 0.0, 0.0])

    def _get_initial_state(self) -> np.ndarray:
        """Get random initial state."""
        # Random initial orientation (small perturbation from identity)
        random_euler = np.random.uniform(-np.pi/2, np.pi/2, 3)
        self.current_quat = self._euler_to_quat(random_euler)

        # Random initial angular velocity
        self.current_omega = np.random.uniform(-0.1, 0.1, 3)

        # Random target orientation
        target_euler = np.random.uniform(-np.pi, np.pi, 3)
        self.target_quat = self._euler_to_quat(target_euler)

        return np.concatenate([self.current_quat, self.current_omega])

    def _get_target_state(self) -> np.ndarray:
        """Get target state."""
        return self.target_quat

    def _get_observation(self) -> np.ndarray:
        """Get current observation."""
        return np.concatenate([
            self.current_quat,
            self.current_omega,
            self.target_quat
        ])

    def _apply_action(self, action: np.ndarray):
        """Apply torque action."""
        # Clip action
        torque = self.clip_action(action)
        self.current_torque = torque

    def _simulate(self):
        """Simulate attitude dynamics.

        Quaternion kinematics:
        dq/dt = 0.5 * omega * q
        where omega = [0, omega_x, omega_y, omega_z] (quaternion form)
        """
        # Dynamics (simplified, no moment of inertia)
        J = np.diag([1.0, 1.0, 1.0])  # Diagonal inertia matrix
        alpha = np.linalg.solve(J, self.current_torque)

        # Integrate angular velocity
        self.current_omega += alpha * self.dt

        # Clamp angular velocity
        self.current_omega = np.clip(
            self.current_omega,
            -self.max_angular_velocity,
            self.max_angular_velocity
        )

        # Integrate quaternion
        omega_quat = np.array([0, *self.current_omega])
        quat_dot = 0.5 * self._quat_multiply(omega_quat, self.current_quat)
        self.current_quat += quat_dot * self.dt

        # Normalize quaternion
        self.current_quat /= np.linalg.norm(self.current_quat)

    def _compute_reward(self) -> float:
        """Compute reward based on attitude error."""
        # Quaternion error
        quat_error = self._quat_error(self.current_quat, self.target_quat)

        # Angular velocity penalty
        omega_penalty = np.linalg.norm(self.current_omega)

        # Reward based on type
        if self.reward_type == 'quadratic':
            weight = np.eye(4)
            attitude_reward = self.quadratic_reward(quat_error, weight)
            total_reward = attitude_reward - 0.01 * omega_penalty

        elif self.reward_type == 'l2':
            attitude_reward = self.l2_reward(quat_error, scale=2.0)
            total_reward = attitude_reward - 0.01 * omega_penalty

        elif self.reward_type == 'sparse':
            success = np.linalg.norm(quat_error) < self.target_distance_threshold
            total_reward = self.sparse_reward(success, success_reward=10.0)
            if not success:
                total_reward -= 0.01

        else:
            raise ValueError(f"Unknown reward type: {self.reward_type}")

        return total_reward

    def _is_terminated(self) -> bool:
        """Check if episode is terminated."""
        quat_error = self._quat_error(self.current_quat, self.target_quat)
        return np.linalg.norm(quat_error) < self.target_distance_threshold

    def _update_info(self) -> Dict:
        """Update info dict."""
        quat_error = self._quat_error(self.current_quat, self.target_quat)
        return {
            'quat_error_norm': float(np.linalg.norm(quat_error)),
            'angular_velocity_norm': float(np.linalg.norm(self.current_omega)),
            'torque_norm': float(np.linalg.norm(self.current_torque)),
            'is_success': self._is_terminated()
        }

    def _euler_to_quat(self, euler: np.ndarray) -> np.ndarray:
        """Convert Euler angles (roll, pitch, yaw) to quaternion."""
        roll, pitch, yaw = euler
        cr = np.cos(roll / 2)
        sr = np.sin(roll / 2)
        cp = np.cos(pitch / 2)
        sp = np.sin(pitch / 2)
        cy = np.cos(yaw / 2)
        sy = np.sin(yaw / 2)

        q = np.array([
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy
        ])
        return q / np.linalg.norm(q)

    def _quat_multiply(self, q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        """Multiply two quaternions."""
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2

        return np.array([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2
        ])

    def _quat_error(self, q_current: np.ndarray, q_target: np.ndarray) -> np.ndarray:
        """Compute quaternion error."""
        # q_error = q_target * q_current_conjugate
        q_current_conj = np.array([q_current[0], -q_current[1], -q_current[2], -q_current[3]])
        return self._quat_multiply(q_target, q_current_conj)


class TrajectoryTrackingEnv(SpaceDynEnv, ContinuousActionMixin, RewardShapingMixin):
    """Space robot trajectory tracking environment.

    Task: Control joint angles to follow a desired trajectory.

    Observation: [joint_angles, joint_velocities, target_angles]
    Action: [joint_torques]
    """

    def __init__(
        self,
        num_joints: int = 2,
        max_torque: float = 10.0,
        max_velocity: float = 2.0,
        dt: float = 0.01,
        max_steps: int = 500,
        reward_type: str = 'quadratic',
        trajectory_type: str = 'sinusoidal',
        success_threshold: float = 0.05
    ):
        """Initialize trajectory tracking environment.

        Args:
            num_joints: Number of joints
            max_torque: Maximum joint torque
            max_velocity: Maximum joint velocity
            dt: Simulation time step
            max_steps: Maximum episode length
            reward_type: 'quadratic', 'l2', or 'sparse'
            trajectory_type: 'sinusoidal', 'polynomial', or 'random'
            success_threshold: Success threshold (rad)
        """
        from spacedyn.models import create_simple_2link_model

        # Create model
        self.model = create_simple_2link_model()
        self.num_joints = num_joints

        # Observation space
        obs_dim = num_joints * 3  # angles, velocities, target angles
        observation_space = ('Box', obs_dim, -np.inf, np.inf)

        # Action space
        action_space = ('Box', num_joints, -max_torque, max_torque)

        # Initialize base class
        super().__init__(
            model_parameters=self.model,
            observation_space=observation_space,
            action_space=action_space,
            dt=dt,
            max_steps=max_steps,
            reward_scale=1.0
        )

        # Environment parameters
        self.max_torque = max_torque
        self.max_velocity = max_velocity
        self.reward_type = reward_type
        self.trajectory_type = trajectory_type
        self.success_threshold = success_threshold

        # State
        self.joint_angles = np.zeros(num_joints)
        self.joint_velocities = np.zeros(num_joints)
        self.target_angles = np.zeros(num_joints)
        self.target_velocities = np.zeros(num_joints)
        self.current_torque = np.zeros(num_joints)

    def _get_initial_state(self) -> np.ndarray:
        """Get random initial state."""
        self.joint_angles = np.random.uniform(-np.pi/2, np.pi/2, self.num_joints)
        self.joint_velocities = np.zeros(self.num_joints)
        return np.concatenate([self.joint_angles, self.joint_velocities])

    def _get_target_state(self) -> np.ndarray:
        """Get target state (updated during simulation)."""
        return self.target_angles

    def _get_observation(self) -> np.ndarray:
        """Get current observation."""
        return np.concatenate([
            self.joint_angles,
            self.joint_velocities,
            self.target_angles
        ])

    def _apply_action(self, action: np.ndarray):
        """Apply joint torques."""
        self.current_torque = self.clip_action(action)

    def _simulate(self):
        """Simulate trajectory following."""
        # Update target based on trajectory type
        self.target_angles = self._get_target_trajectory(self.current_step * self.dt)

        # Simple dynamics: joint_acceleration = torque / inertia
        inertia = 1.0  # Simplified
        joint_acceleration = self.current_torque / inertia

        # Integrate
        self.joint_velocities += joint_acceleration * self.dt

        # Clamp velocities
        self.joint_velocities = np.clip(
            self.joint_velocities,
            -self.max_velocity,
            self.max_velocity
        )

        # Integrate positions
        self.joint_angles += self.joint_velocities * self.dt

        # Wrap angles to [-pi, pi]
        self.joint_angles = (self.joint_angles + np.pi) % (2 * np.pi) - np.pi

    def _get_target_trajectory(self, t: float) -> np.ndarray:
        """Get target trajectory at time t."""
        if self.trajectory_type == 'sinusoidal':
            freq = np.array([0.5, 0.8])[:self.num_joints]
            amp = np.array([np.pi/3, np.pi/4])[:self.num_joints]
            return amp * np.sin(freq * t)

        elif self.trajectory_type == 'polynomial':
            # Fifth-order polynomial trajectory
            T = self.max_steps * self.dt
            if t < T:
                tau = t / T
                return np.pi/2 * (10 * tau**3 - 15 * tau**4 + 6 * tau**5) * np.ones(self.num_joints)
            else:
                return np.zeros(self.num_joints)

        elif self.trajectory_type == 'random':
            # Random waypoints
            phase = np.random.uniform(0, 2*np.pi, self.num_joints)
            return np.pi/3 * np.sin(2 * np.pi * t / (self.max_steps * self.dt) + phase)

        else:
            return np.zeros(self.num_joints)

    def _compute_reward(self) -> float:
        """Compute reward based on tracking error."""
        error = self.joint_angles - self.target_angles
        velocity_error = self.joint_velocities - self.target_velocities

        if self.reward_type == 'quadratic':
            weight = np.eye(self.num_joints)
            position_reward = self.quadratic_reward(error, weight)
            velocity_weight = 0.1 * np.eye(self.num_joints)
            velocity_reward = self.quadratic_reward(velocity_error, velocity_weight)
            total_reward = position_reward + velocity_reward

        elif self.reward_type == 'l2':
            position_reward = self.l2_reward(error, scale=2.0)
            velocity_reward = self.l2_reward(velocity_error, scale=0.2)
            total_reward = position_reward + velocity_reward

        elif self.reward_type == 'sparse':
            success = np.linalg.norm(error) < self.success_threshold
            total_reward = self.sparse_reward(success, success_reward=10.0)
            if not success:
                total_reward -= 0.01

        else:
            raise ValueError(f"Unknown reward type: {self.reward_type}")

        return total_reward

    def _is_terminated(self) -> bool:
        """Check if episode is terminated."""
        error = self.joint_angles - self.target_angles
        return np.linalg.norm(error) < self.success_threshold

    def _update_info(self) -> Dict:
        """Update info dict."""
        error = self.joint_angles - self.target_angles
        return {
            'position_error_norm': float(np.linalg.norm(error)),
            'velocity_norm': float(np.linalg.norm(self.joint_velocities)),
            'torque_norm': float(np.linalg.norm(self.current_torque)),
            'is_success': self._is_terminated()
        }


class GraspingEnv(SpaceDynEnv, ContinuousActionMixin, RewardShapingMixin):
    """Robotic grasping environment.

    Task: Control gripper to grasp a target object.

    Observation: [gripper_position (3), gripper_velocity (3), object_position (3)]
    Action: [position_command (3)]
    """

    def __init__(
        self,
        max_position_change: float = 0.1,
        dt: float = 0.01,
        max_steps: int = 200,
        reward_type: str = 'distance',
        grasp_distance_threshold: float = 0.05,
        grasp_success: bool = True
    ):
        """Initialize grasping environment.

        Args:
            max_position_change: Maximum position change per step
            dt: Simulation time step
            max_steps: Maximum episode length
            reward_type: 'distance', 'sparse', or 'dense'
            grasp_distance_threshold: Distance for successful grasp
            grasp_success: Whether to check grasping success
        """
        # Dummy model for base class
        from spacedyn.models import create_simple_2link_model
        self.model = create_simple_2link_model()

        # Observation space: [pos(3), vel(3), obj_pos(3)]
        obs_dim = 9
        observation_space = ('Box', obs_dim, -1.0, 1.0)

        # Action space: [dx, dy, dz]
        action_dim = 3
        action_space = ('Box', action_dim, -max_position_change, max_position_change)

        # Initialize base class
        super().__init__(
            model_parameters=self.model,
            observation_space=observation_space,
            action_space=action_space,
            dt=dt,
            max_steps=max_steps,
            reward_scale=1.0
        )

        # Environment parameters
        self.max_position_change = max_position_change
        self.reward_type = reward_type
        self.grasp_distance_threshold = grasp_distance_threshold
        self.grasp_success = grasp_success

        # State
        self.gripper_position = np.zeros(3)
        self.gripper_velocity = np.zeros(3)
        self.object_position = np.zeros(3)
        self.object_velocity = np.zeros(3)

    def _get_initial_state(self) -> np.ndarray:
        """Get random initial state."""
        # Gripper starts at origin
        self.gripper_position = np.zeros(3)
        self.gripper_velocity = np.zeros(3)

        # Object at random position
        self.object_position = np.random.uniform(-0.5, 0.5, 3)
        self.object_position[2] = np.abs(self.object_position[2])  # Keep z positive

        return np.concatenate([self.gripper_position, self.gripper_velocity])

    def _get_target_state(self) -> np.ndarray:
        """Get target state."""
        return self.object_position

    def _get_observation(self) -> np.ndarray:
        """Get current observation."""
        return np.concatenate([
            self.gripper_position,
            self.gripper_velocity,
            self.object_position
        ])

    def _apply_action(self, action: np.ndarray):
        """Apply position command."""
        self.current_action = self.clip_action(action)

    def _simulate(self):
        """Simulate grasping dynamics."""
        # Update gripper position
        self.gripper_position += self.current_action

        # Compute velocity
        self.gripper_velocity = self.current_action / self.dt

        # Clamp position
        self.gripper_position = np.clip(self.gripper_position, -1.0, 1.0)

        # Simple object dynamics (no physics)
        self.object_velocity = np.zeros(3)

    def _compute_reward(self) -> float:
        """Compute reward based on distance to object."""
        distance = np.linalg.norm(self.gripper_position - self.object_position)

        if self.reward_type == 'distance':
            # Negative distance reward
            total_reward = -distance

        elif self.reward_type == 'dense':
            # Shaped reward with bonus for being close
            total_reward = -distance
            if distance < self.grasp_distance_threshold * 2:
                total_reward += 2.0

        elif self.reward_type == 'sparse':
            # Sparse reward
            success = distance < self.grasp_distance_threshold
            total_reward = self.sparse_reward(success, success_reward=10.0)

        else:
            raise ValueError(f"Unknown reward type: {self.reward_type}")

        return total_reward

    def _is_terminated(self) -> bool:
        """Check if episode is terminated."""
        if not self.grasp_success:
            return False

        distance = np.linalg.norm(self.gripper_position - self.object_position)
        return distance < self.grasp_distance_threshold

    def _update_info(self) -> Dict:
        """Update info dict."""
        distance = np.linalg.norm(self.gripper_position - self.object_position)
        return {
            'distance_to_object': float(distance),
            'velocity_norm': float(np.linalg.norm(self.gripper_velocity)),
            'is_success': self._is_terminated()
        }
