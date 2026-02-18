"""Reaction space control for free-floating space robots."""

import numpy as np
from typing import Optional, Tuple, Dict, List
from dataclasses import dataclass
from scipy.linalg import pinv

from .classical import PDController


@dataclass
class ReactionConfig:
    """Reaction space controller configuration."""
    enable_null_space: bool = True
    enable_base_regulation: bool = True
    null_space_damping: float = 1.0
    base_regulation_gain: float = 10.0
    base_velocity_limit: float = 0.1  # rad/s
    base_position_limit: float = 0.1  # rad


class ReactionSpaceController:
    """Reaction space controller for free-floating space robots.

    Computes control inputs that minimize base reaction torques while
    achieving end-effector tasks.

    Attributes:
        config: Controller configuration
        null_space_damping: Damping in null space
        base_regulation_gain: Gain for base regulation
    """

    def __init__(
        self,
        num_joints: int,
        config: Optional[ReactionConfig] = None
    ):
        """Initialize reaction space controller.

        Args:
            num_joints: Number of manipulator joints
            config: Controller configuration
        """
        self.num_joints = num_joints
        self.config = config or ReactionConfig()

        # Controllers
        self.base_regulator = PDController(
            kp=self.config.base_regulation_gain,
            kd=self.config.base_regulation_gain * 0.5
        )

        # State
        self.base_position = np.zeros(3)  # [x, y, z]
        self.base_attitude = np.array([1.0, 0.0, 0.0, 0.0])  # Quaternion [w, x, y, z]
        self.base_velocity = np.zeros(6)  # [vx, vy, vz, wx, wy, wz]

    def reset(self):
        """Reset controller state."""
        self.base_position = np.zeros(3)
        self.base_attitude = np.array([1.0, 0.0, 0.0, 0.0])
        self.base_velocity = np.zeros(6)
        self.base_regulator.reset()

    def compute_reaction_aware_torque(
        self,
        task_torque: np.ndarray,
        J: np.ndarray,
        M: np.ndarray,
        q_dot: np.ndarray
    ) -> np.ndarray:
        """Compute reaction-aware control torque.

        Args:
            task_torque: Task space control torque
            J: Task Jacobian [6 x n]
            M: Inertia matrix [n x n]
            q_dot: Joint velocities [n]

        Returns:
            np.ndarray: Joint torques with reaction compensation
        """
        # Task space torque
        tau_task = task_torque

        # Null space control (minimize base reaction)
        tau_null = np.zeros(self.num_joints)
        if self.config.enable_null_space:
            tau_null = self._compute_null_space_control(J, M, q_dot)

        # Base regulation (prevent excessive base motion)
        tau_base = np.zeros(self.num_joints)
        if self.config.enable_base_regulation:
            tau_base = self._compute_base_regulation(J, q_dot)

        # Total torque
        tau_total = tau_task + tau_null + tau_base

        return tau_total

    def _compute_null_space_control(
        self,
        J: np.ndarray,
        M: np.ndarray,
        q_dot: np.ndarray
    ) -> np.ndarray:
        """Compute null space control to minimize base reaction.

        Args:
            J: Task Jacobian
            M: Inertia matrix
            q_dot: Joint velocities

        Returns:
            np.ndarray: Null space torque
        """
        # Null space projector
        J_pinv = pinv(J)
        N = np.eye(self.num_joints) - J_pinv @ J

        # Minimum-norm solution: dampen joint velocities
        tau_damping = -self.config.null_space_damping * q_dot

        # Project into null space
        tau_null = N @ tau_damping

        return tau_null

    def _compute_base_regulation(
        self,
        J: np.ndarray,
        q_dot: np.ndarray
    ) -> np.ndarray:
        """Compute base regulation control.

        Args:
            J: Task Jacobian
            q_dot: Joint velocities

        Returns:
            np.ndarray: Base regulation torque
        """
        # Map joint velocities to base velocities
        # Base Jacobian (simplified)
        J_base = self._compute_base_jacobian(J)

        # Current base velocity
        base_vel = J_base @ q_dot

        # Regulation: drive base velocity to zero
        tau_reg = -self.config.base_regulation_gain * base_vel

        # Map back to joint space
        J_base_pinv = pinv(J_base)
        tau_joints = J_base_pinv.T @ tau_reg

        return tau_joints

    def _compute_base_jacobian(
        self,
        J: np.ndarray
    ) -> np.ndarray:
        """Compute base Jacobian (simplified).

        Args:
            J: End-effector Jacobian

        Returns:
            np.ndarray: Base Jacobian
        """
        # Simplified: assume base Jacobian is part of total Jacobian
        # In practice, would compute using momentum conservation
        return J[:6, :]

    def compute_admittance_control(
        self,
        J: np.ndarray,
        q_dot: np.ndarray,
        base_torque_limit: float = 10.0
    ) -> np.ndarray:
        """Compute admittance control to limit base reaction.

        Args:
            J: Jacobian
            q_dot: Joint velocities
            base_torque_limit: Maximum allowed base torque

        Returns:
            np.ndarray: Admittance control torque
        """
        # Compute base reaction torque
        tau_base = self._compute_base_reaction(J, q_dot)

        # Scale joint commands if base torque exceeds limit
        scale_factor = 1.0
        if np.linalg.norm(tau_base) > base_torque_limit:
            scale_factor = base_torque_limit / np.linalg.norm(tau_base)

        tau_admittance = scale_factor * q_dot

        return tau_admittance

    def _compute_base_reaction(
        self,
        J: np.ndarray,
        q_dot: np.ndarray
    ) -> np.ndarray:
        """Compute base reaction torque.

        Args:
            J: Jacobian
            q_dot: Joint velocities

        Returns:
            np.ndarray: Base reaction torque
        """
        # Simplified: base reaction is -J^T * tau_joints
        # In practice, would use full momentum conservation
        tau_joints = q_dot  # Simplified
        tau_base = -J.T @ tau_joints

        return tau_base

    def update_base_state(
        self,
        base_position: np.ndarray,
        base_attitude: np.ndarray,
        base_velocity: np.ndarray
    ):
        """Update base state.

        Args:
            base_position: Base position [x, y, z]
            base_attitude: Base attitude quaternion [w, x, y, z]
            base_velocity: Base velocity [vx, vy, vz, wx, wy, wz]
        """
        self.base_position = base_position
        self.base_attitude = base_attitude
        self.base_velocity = base_velocity


class BaseReactionCompensator:
    """Base reaction compensator for space robot manipulators.

    Computes compensation torques to counteract base reactions from
    manipulator motion.

    Attributes:
        base_mass: Base mass [kg]
        base_inertia: Base inertia tensor [kg m^2]
        manipulator_mass: Total manipulator mass [kg]
    """

    def __init__(
        self,
        base_mass: float,
        base_inertia: np.ndarray,
        manipulator_mass: float
    ):
        """Initialize base reaction compensator.

        Args:
            base_mass: Base mass [kg]
            base_inertia: Base inertia tensor [kg m^2]
            manipulator_mass: Total manipulator mass [kg]
        """
        self.base_mass = base_mass
        self.base_inertia = base_inertia
        self.manipulator_mass = manipulator_mass

        # Compensation gains
        self.position_gain = 1.0
        self.attitude_gain = 1.0

    def compute_compensation_torques(
        self,
        q: np.ndarray,
        q_dot: np.ndarray,
        q_ddot: np.ndarray,
        manipulator_jacobians: List[np.ndarray]
    ) -> np.ndarray:
        """Compute compensation torques.

        Args:
            q: Joint positions
            q_dot: Joint velocities
            q_ddot: Joint accelerations
            manipulator_jacobians: List of Jacobians for each link

        Returns:
            np.ndarray: Compensation torques [6] (force + torque)
        """
        # Momentum conservation: M_base * v_base + sum(m_link * v_link) = 0

        # Total manipulator momentum
        p_manip = np.zeros(3)  # Linear momentum
        L_manip = np.zeros(3)  # Angular momentum

        for i, J in enumerate(manipulator_jacobians):
            # Link velocity
            v_link = J[:3, :] @ q_dot
            omega_link = J[3:, :] @ q_dot

            # Link mass (simplified)
            m_link = self.manipulator_mass / len(manipulator_jacobians)

            # Momentum contribution
            p_manip += m_link * v_link
            L_manip += m_link * v_link  # Simplified

        # Base reaction force/torque
        F_base = -p_manip
        tau_base = -L_manip

        # Compensation torques
        compensation = np.concatenate([
            self.position_gain * F_base,
            self.attitude_gain * tau_base
        ])

        return compensation

    def estimate_base_reaction(
        self,
        q: np.ndarray,
        q_dot: np.ndarray,
        J_end_effector: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Estimate base reaction from end-effector motion.

        Args:
            q: Joint positions
            q_dot: Joint velocities
            J_end_effector: End-effector Jacobian

        Returns:
            Tuple: (base_force, base_torque)
        """
        # End-effector velocity
        v_ee = J_end_effector[:3, :] @ q_dot
        omega_ee = J_end_effector[3:, :] @ q_dot

        # Estimate base reaction (simplified)
        base_force = -self.manipulator_mass * v_ee
        base_torque = -self.manipulator_mass * np.cross(q[:3], v_ee)

        return base_force, base_torque


class TaskPriorityController:
    """Task priority controller for multi-task space robot control.

    Executes tasks in priority order with null space optimization.

    Attributes:
        num_joints: Number of joints
        num_tasks: Number of tasks
    """

    def __init__(
        self,
        num_joints: int,
        num_tasks: int
    ):
        """Initialize task priority controller.

        Args:
            num_joints: Number of joints
            num_tasks: Number of tasks
        """
        self.num_joints = num_joints
        self.num_tasks = num_tasks

        # Task priorities (lower number = higher priority)
        self.priorities = list(range(num_tasks))

    def compute_control(
        self,
        tasks: List[Dict],
        q: np.ndarray,
        q_dot: np.ndarray
    ) -> np.ndarray:
        """Compute control with task priorities.

        Args:
            tasks: List of task dictionaries
                Each dict: {'J': Jacobian, 'xd': desired velocity, 'gain': task gain}
            q: Joint positions
            q_dot: Joint velocities

        Returns:
            np.ndarray: Joint velocities
        """
        # Sort tasks by priority
        sorted_tasks = sorted(enumerate(tasks), key=lambda x: x[0])

        q_dot_cmd = np.zeros(self.num_joints)
        projector = np.eye(self.num_joints)

        for task_idx, task in sorted_tasks:
            J = task['J']
            xd = task['xd']
            gain = task.get('gain', 1.0)

            # Task velocity
            q_dot_task = gain * pinv(J) @ xd

            # Project into null space of higher-priority tasks
            q_dot_cmd += projector @ q_dot_task

            # Update projector
            projector = np.eye(self.num_joints) - pinv(J) @ J @ projector

        return q_dot_cmd

    def add_null_space_damping(
        self,
        q_dot_cmd: np.ndarray,
        J_list: List[np.ndarray],
        damping: float = 1.0
    ) -> np.ndarray:
        """Add damping in the null space of all tasks.

        Args:
            q_dot_cmd: Commanded joint velocities
            J_list: List of task Jacobians
            damping: Damping gain

        Returns:
            np.ndarray: Joint velocities with damping
        """
        # Compute combined null space projector
        projector = np.eye(self.num_joints)

        for J in J_list:
            projector = np.eye(self.num_joints) - pinv(J) @ J @ projector

        # Damping term
        q_dot_damping = -damping * projector @ q_dot_cmd

        return q_dot_cmd + q_dot_damping


class CoupledDynamicsController:
    """Coupled dynamics controller for orbital-attitude-manipulator system.

    Coordinates control across orbital, attitude, and manipulator dynamics.

    Attributes:
        orbital_gain: Orbital control gain
        attitude_gain: Attitude control gain
        manipulator_gain: Manipulator control gain
    """

    def __init__(
        self,
        orbital_gain: float = 1.0,
        attitude_gain: float = 10.0,
        manipulator_gain: float = 5.0
    ):
        """Initialize coupled dynamics controller.

        Args:
            orbital_gain: Orbital control gain
            attitude_gain: Attitude control gain
            manipulator_gain: Manipulator control gain
        """
        self.orbital_gain = orbital_gain
        self.attitude_gain = attitude_gain
        self.manipulator_gain = manipulator_gain

        # Controllers
        self.orbital_ctrl = PDController(kp=orbital_gain, kd=orbital_gain * 0.5)
        self.attitude_ctrl = PDController(kp=attitude_gain, kd=attitude_gain * 0.5)
        self.manipulator_ctrl = PDController(kp=manipulator_gain, kd=manipulator_gain * 0.5)

    def compute_coupled_control(
        self,
        orbital_state: np.ndarray,
        orbital_target: np.ndarray,
        attitude_state: np.ndarray,
        attitude_target: np.ndarray,
        manipulator_state: np.ndarray,
        manipulator_target: np.ndarray,
        dt: Optional[float] = None
    ) -> Dict[str, np.ndarray]:
        """Compute coupled control across all subsystems.

        Args:
            orbital_state: Orbital state [r, v]
            orbital_target: Target orbital state
            attitude_state: Attitude state [q, omega]
            attitude_target: Target attitude quaternion
            manipulator_state: Manipulator joint angles [q]
            manipulator_target: Target joint angles
            dt: Time step

        Returns:
            dict: Control inputs for each subsystem
        """
        # Orbital control
        orbital_error = orbital_target - orbital_state
        orbital_control = self.orbital_ctrl.control(orbital_error[:3], orbital_error[3:6], dt)

        # Attitude control (simplified)
        attitude_error = attitude_target - attitude_state[:4]
        # Use only quaternion for attitude control
        attitude_control = self.attitude_ctrl.control(attitude_error[:3], None, dt)

        # Manipulator control
        manipulator_error = manipulator_target - manipulator_state
        manipulator_control = self.manipulator_ctrl.control(
            manipulator_error,
            np.zeros_like(manipulator_state),  # Simplified: no velocity feedback
            dt
        )

        return {
            'orbital': orbital_control,
            'attitude': attitude_control,
            'manipulator': manipulator_control
        }

    def reset(self):
        """Reset all controllers."""
        self.orbital_ctrl.reset()
        self.attitude_ctrl.reset()
        self.manipulator_ctrl.reset()
