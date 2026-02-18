"""Flexible body dynamics."""

import numpy as np
from typing import List, Tuple, Optional, Callable
from dataclasses import dataclass


@dataclass
class ModalParameters:
    """Modal parameters for a flexible body.

    Attributes:
        natural_frequencies: Natural frequencies [rad/s]
        damping_ratios: Modal damping ratios
        mode_shapes: Mode shape vectors
        modal_masses: Modal masses [kg]
    """
    natural_frequencies: np.ndarray
    damping_ratios: np.ndarray
    mode_shapes: np.ndarray
    modal_masses: np.ndarray

    def __post_init__(self):
        n_modes = len(self.natural_frequencies)
        assert len(self.damping_ratios) == n_modes
        assert self.mode_shapes.shape[1] == n_modes
        assert len(self.modal_masses) == n_modes


class FlexibleBody:
    """Flexible body dynamics using modal analysis.

    Models flexible structures using modal coordinates.
    """

    def __init__(
        self,
        modal_params: ModalParameters,
        attachment_point: np.ndarray = None
    ):
        """Initialize flexible body.

        Args:
            modal_params: Modal parameters
            attachment_point: Point where body attaches to rigid body [m]
        """
        self.modal_params = modal_params
        self.num_modes = len(modal_params.natural_frequencies)
        self.attachment_point = attachment_point if attachment_point is not None else np.zeros(3)

        # Modal coordinates and velocities
        self.q = np.zeros(self.num_modes)  # Modal displacements
        self.q_dot = np.zeros(self.num_modes)  # Modal velocities

    def compute_matrices(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute modal mass, stiffness, and damping matrices.

        Returns:
            Tuple of (M, C, K) matrices
        """
        n = self.num_modes

        # Modal mass matrix (diagonal in modal coordinates)
        M = np.diag(self.modal_params.modal_masses)

        # Modal stiffness matrix
        K = np.diag([
            self.modal_params.modal_masses[i] * self.modal_params.natural_frequencies[i]**2
            for i in range(n)
        ])

        # Modal damping matrix
        C = np.diag([
            2 * self.modal_params.damping_ratios[i] *
            self.modal_params.modal_masses[i] *
            self.modal_params.natural_frequencies[i]
            for i in range(n)
        ])

        return M, C, K

    def compute_forces(
        self,
        q: np.ndarray,
        q_dot: np.ndarray,
        external_forces: np.ndarray = None
    ) -> np.ndarray:
        """Compute modal forces.

        Args:
            q: Modal displacements
            q_dot: Modal velocities
            external_forces: External forces [N]

        Returns:
            Modal force vector
        """
        M, C, K = self.compute_matrices()

        # Elastic forces
        f_elastic = -K @ q

        # Damping forces
        f_damping = -C @ q_dot

        # External forces projected onto modes
        if external_forces is not None:
            # Project physical forces to modal coordinates
            f_external = self.modal_params.mode_shapes.T @ external_forces
        else:
            f_external = np.zeros(self.num_modes)

        return f_elastic + f_damping + f_external

    def propagate(
        self,
        dt: float,
        external_forces: np.ndarray = None
    ):
        """Propagate flexible body dynamics using RK4 integration.

        Args:
            dt: Time step [s]
            external_forces: External forces [N]
        """
        def derivatives(q, q_dot):
            M, C, K = self.compute_matrices()

            # Equations of motion: M*q_dd + C*q_d + K*q = f
            f_modal = self.compute_forces(q, q_dot, external_forces)

            # Solve for accelerations
            q_dd = np.linalg.solve(M, f_modal)

            return q_dot, q_dd

        # RK4 integration
        q = self.q
        q_dot = self.q_dot

        k1_q, k1_qd = derivatives(q, q_dot)
        k2_q, k2_qd = derivatives(q + 0.5*dt*k1_q, q_dot + 0.5*dt*k1_qd)
        k3_q, k3_qd = derivatives(q + 0.5*dt*k2_q, q_dot + 0.5*dt*k2_qd)
        k4_q, k4_qd = derivatives(q + dt*k3_q, q_dot + dt*k3_qd)

        self.q = q + (dt/6.0) * (k1_q + 2*k2_q + 2*k3_q + k4_q)
        self.q_dot = q_dot + (dt/6.0) * (k1_qd + 2*k2_qd + 2*k3_qd + k4_qd)

    def compute_displacement(self, point: np.ndarray = None) -> np.ndarray:
        """Compute physical displacement at a point.

        Args:
            point: Point to compute displacement at (uses attachment point if None)

        Returns:
            Displacement vector [m]
        """
        if point is None:
            point = self.attachment_point

        # Displacement = sum(q_i * phi_i)
        displacement = self.modal_params.mode_shapes @ self.q

        return displacement

    def compute_velocity(self, point: np.ndarray = None) -> np.ndarray:
        """Compute physical velocity at a point.

        Args:
            point: Point to compute velocity at (uses attachment point if None)

        Returns:
            Velocity vector [m/s]
        """
        if point is None:
            point = self.attachment_point

        # Velocity = sum(q_dot_i * phi_i)
        velocity = self.modal_params.mode_shapes @ self.q_dot

        return velocity

    def compute_tip_deflection(self) -> float:
        """Compute tip deflection magnitude.

        Returns:
            Tip deflection [m]
        """
        displacement = self.compute_displacement()
        return np.linalg.norm(displacement)

    def get_modal_energy(self) -> Tuple[float, float]:
        """Get modal kinetic and potential energy.

        Returns:
            Tuple of (kinetic_energy, potential_energy)
        """
        M, C, K = self.compute_matrices()

        # Kinetic energy: 0.5 * q_dot^T * M * q_dot
        T = 0.5 * self.q_dot.T @ M @ self.q_dot

        # Potential energy: 0.5 * q^T * K * q
        V = 0.5 * self.q.T @ K @ self.q

        return float(T), float(V)

    def reset(self):
        """Reset modal coordinates to zero."""
        self.q = np.zeros(self.num_modes)
        self.q_dot = np.zeros(self.num_modes)

    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get current state.

        Returns:
            Tuple of (q, q_dot)
        """
        return self.q.copy(), self.q_dot.copy()

    def set_state(self, q: np.ndarray, q_dot: np.ndarray):
        """Set state.

        Args:
            q: Modal displacements
            q_dot: Modal velocities
        """
        self.q = np.asarray(q).copy()
        self.q_dot = np.asarray(q_dot).copy()
