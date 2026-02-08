"""State variables for SpaceDyn dynamics."""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class SpaceDynState:
    """System state variables for SpaceDyn dynamics.

    This class stores the complete dynamic state of a multi-body system,
    including base state, joint states, link states, and external forces.

    Attributes:
        Base State:
            base_position: Base position R0 [m]
            base_orientation: Base orientation matrix A0 (3x3 direction cosine)
            base_velocity: Base linear velocity v0 [m/s]
            base_angular_velocity: Base angular velocity w0 [rad/s]
            base_quaternion: Base quaternion Qtn0 [q0, q1, q2, q3]

        Joint State:
            joint_angles: Joint angles q [rad] (size: num_q)
            joint_velocities: Joint velocities qd [rad/s] (size: num_q)
            joint_accelerations: Joint accelerations qdd [rad/s^2] (size: num_q)

        Link State:
            link_positions: Position of each link RR [m] (size: num_links)
            link_velocities: Linear velocity of each link vv [m/s] (size: num_links)
            link_angular_velocities: Angular velocity of each link ww [rad/s] (size: num_links)

        Coordinate Transformations:
            transform_matrices: Coordinate transformation matrices AA (size: num_links)

        End Effectors:
            end_effector_positions: End effector positions (size: num_end_effectors)
            end_effector_orientations: End effector orientations (size: num_end_effectors)

        Forces and Torques:
            base_force: External force on base F0 [N]
            base_torque: External torque on base T0 [N*m]
            joint_torques: Joint torques tau [N*m] (size: num_q)
            external_forces: External forces on each link Fe [N] (size: num_q)
            external_torques: External torques on each link Te [N*m] (size: num_q)

        Accelerations (computed):
            vd0: Base linear acceleration [m/s^2]
            wd0: Base angular acceleration [rad/s^2]
    """

    # Base state
    base_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    base_orientation: np.ndarray = field(default_factory=lambda: np.eye(3))
    base_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    base_angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    base_quaternion: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))

    # Joint state
    joint_angles: np.ndarray = field(default_factory=lambda: np.array([]))
    joint_velocities: np.ndarray = field(default_factory=lambda: np.array([]))
    joint_accelerations: np.ndarray = field(default_factory=lambda: np.array([]))

    # Link state
    link_positions: List[np.ndarray] = field(default_factory=list)
    link_velocities: List[np.ndarray] = field(default_factory=list)
    link_angular_velocities: List[np.ndarray] = field(default_factory=list)

    # Coordinate transformations
    transform_matrices: List[np.ndarray] = field(default_factory=list)

    # End effectors
    end_effector_positions: List[np.ndarray] = field(default_factory=list)
    end_effector_orientations: List[np.ndarray] = field(default_factory=list)

    # Forces and torques
    base_force: np.ndarray = field(default_factory=lambda: np.zeros(3))
    base_torque: np.ndarray = field(default_factory=lambda: np.zeros(3))
    joint_torques: np.ndarray = field(default_factory=lambda: np.array([]))
    external_forces: List[np.ndarray] = field(default_factory=list)
    external_torques: List[np.ndarray] = field(default_factory=list)

    # Accelerations (computed)
    vd0: np.ndarray = field(default_factory=lambda: np.zeros(3))
    wd0: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        """Initialize arrays with correct shapes if needed."""
        if len(self.joint_angles) > 0 and len(self.joint_velocities) == 0:
            self.joint_velocities = np.zeros_like(self.joint_angles)
        if len(self.joint_angles) > 0 and len(self.joint_accelerations) == 0:
            self.joint_accelerations = np.zeros_like(self.joint_angles)
        if len(self.joint_angles) > 0 and len(self.joint_torques) == 0:
            self.joint_torques = np.zeros_like(self.joint_angles)

    def initialize(self, num_links: int, num_joints: int):
        """Initialize state arrays for a given model size.

        Args:
            num_links: Number of links
            num_joints: Number of joints
        """
        # Joint state
        self.joint_angles = np.zeros(num_joints)
        self.joint_velocities = np.zeros(num_joints)
        self.joint_accelerations = np.zeros(num_joints)
        self.joint_torques = np.zeros(num_joints)

        # Link state
        self.link_positions = [np.zeros(3) for _ in range(num_links)]
        self.link_velocities = [np.zeros(3) for _ in range(num_links)]
        self.link_angular_velocities = [np.zeros(3) for _ in range(num_links)]

        # Coordinate transformations
        self.transform_matrices = [np.eye(3) for _ in range(num_links)]

        # External forces/torques
        self.external_forces = [np.zeros(3) for _ in range(num_joints)]
        self.external_torques = [np.zeros(3) for _ in range(num_joints)]

    def copy(self) -> "SpaceDynState":
        """Create a deep copy of the state.

        Returns:
            SpaceDynState: A copy of this state
        """
        state = SpaceDynState()

        # Base state
        state.base_position = self.base_position.copy()
        state.base_orientation = self.base_orientation.copy()
        state.base_velocity = self.base_velocity.copy()
        state.base_angular_velocity = self.base_angular_velocity.copy()
        state.base_quaternion = self.base_quaternion.copy()

        # Joint state
        state.joint_angles = self.joint_angles.copy()
        state.joint_velocities = self.joint_velocities.copy()
        state.joint_accelerations = self.joint_accelerations.copy()

        # Link state
        state.link_positions = [pos.copy() for pos in self.link_positions]
        state.link_velocities = [vel.copy() for vel in self.link_velocities]
        state.link_angular_velocities = [
            ang_vel.copy() for ang_vel in self.link_angular_velocities
        ]

        # Coordinate transformations
        state.transform_matrices = [tm.copy() for tm in self.transform_matrices]

        # End effectors
        state.end_effector_positions = [pos.copy() for pos in self.end_effector_positions]
        state.end_effector_orientations = [
            ori.copy() for ori in self.end_effector_orientations
        ]

        # Forces and torques
        state.base_force = self.base_force.copy()
        state.base_torque = self.base_torque.copy()
        state.joint_torques = self.joint_torques.copy()
        state.external_forces = [force.copy() for force in self.external_forces]
        state.external_torques = [torque.copy() for torque in self.external_torques]

        # Accelerations
        state.vd0 = self.vd0.copy()
        state.wd0 = self.wd0.copy()

        return state

    def to_numpy(self) -> np.ndarray:
        """Convert state to a flat numpy array.

        Returns:
            np.ndarray: Flat state vector
        """
        parts = [
            self.base_position,
            self.base_quaternion,
            self.base_velocity,
            self.base_angular_velocity,
            self.joint_angles,
            self.joint_velocities,
        ]
        return np.concatenate(parts)

    def from_numpy(self, array: np.ndarray, num_joints: int):
        """Set state from a flat numpy array.

        Args:
            array: Flat state vector
            num_joints: Number of joints
        """
        idx = 0

        # Base position (3)
        self.base_position = array[idx : idx + 3]
        idx += 3

        # Base quaternion (4)
        self.base_quaternion = array[idx : idx + 4]
        idx += 4

        # Base velocity (3)
        self.base_velocity = array[idx : idx + 3]
        idx += 3

        # Base angular velocity (3)
        self.base_angular_velocity = array[idx : idx + 3]
        idx += 3

        # Joint angles (num_joints)
        self.joint_angles = array[idx : idx + num_joints]
        idx += num_joints

        # Joint velocities (num_joints)
        self.joint_velocities = array[idx : idx + num_joints]
        idx += num_joints

        # Update orientation matrix from quaternion
        from .parameters import LinkParameters
        from spacedyn.dynamics import CoordinateTransforms
        self.base_orientation = CoordinateTransforms.qtn2dc(self.base_quaternion)

    def compute_kinetic_energy(self, model_params) -> float:
        """Compute total kinetic energy of the system.

        Args:
            model_params: ModelParameters object

        Returns:
            float: Total kinetic energy [J]
        """
        KE = 0.0

        # Base kinetic energy
        v0 = self.base_velocity
        w0 = self.base_angular_velocity
        I0 = model_params.base_params.inertia
        m0 = model_params.base_params.mass

        KE_trans = 0.5 * m0 * np.dot(v0, v0)
        KE_rot = 0.5 * np.dot(w0, I0 @ w0)
        KE += KE_trans + KE_rot

        # Link kinetic energies
        for i, link_param in enumerate(model_params.link_params):
            v_i = self.link_velocities[i]
            w_i = self.link_angular_velocities[i]
            I_i = link_param.inertia
            m_i = link_param.mass

            KE_trans = 0.5 * m_i * np.dot(v_i, v_i)
            KE_rot = 0.5 * np.dot(w_i, I_i @ w_i)
            KE += KE_trans + KE_rot

        return KE

    def compute_potential_energy(self, model_params, gravity: np.ndarray) -> float:
        """Compute total potential energy of the system.

        Args:
            model_params: ModelParameters object
            gravity: Gravity vector [m/s^2]

        Returns:
            float: Total potential energy [J]
        """
        PE = 0.0
        g = gravity

        # Base potential energy
        m0 = model_params.base_params.mass
        PE += -m0 * np.dot(g, self.base_position)

        # Link potential energies
        for i, link_param in enumerate(model_params.link_params):
            m_i = link_param.mass
            PE += -m_i * np.dot(g, self.link_positions[i])

        return PE

    def compute_total_energy(self, model_params, gravity: np.ndarray) -> float:
        """Compute total mechanical energy of the system.

        Args:
            model_params: ModelParameters object
            gravity: Gravity vector [m/s^2]

        Returns:
            float: Total energy [J]
        """
        return self.compute_kinetic_energy(model_params) + self.compute_potential_energy(
            model_params, gravity
        )
