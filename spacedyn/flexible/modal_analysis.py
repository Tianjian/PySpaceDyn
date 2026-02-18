"""Modal analysis utilities."""

import numpy as np
from typing import List, Tuple, Optional
from scipy.linalg import eigh
from .flexible_body import ModalParameters, FlexibleBody


class ModalAnalysis:
    """Modal analysis for flexible structures."""

    @staticmethod
    def compute_eigenmodes(
        M: np.ndarray,
        K: np.ndarray,
        num_modes: Optional[int] = None,
        normalize: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute eigenmodes of a structure.

        Solves generalized eigenvalue problem: K*phi = lambda*M*phi

        Args:
            M: Mass matrix
            K: Stiffness matrix
            num_modes: Number of modes to compute (all if None)
            normalize: Whether to normalize mode shapes

        Returns:
            Tuple of (frequencies, mode_shapes, modal_masses)
        """
        # Solve generalized eigenvalue problem
        eigenvalues, eigenvectors = eigh(K, M)

        # Ensure eigenvalues are positive (filter numerical issues)
        eigenvalues = np.maximum(eigenvalues, 1e-10)

        # Natural frequencies: omega = sqrt(lambda)
        frequencies = np.sqrt(eigenvalues)

        # Sort by frequency
        idx = np.argsort(frequencies)
        frequencies = frequencies[idx]
        eigenvectors = eigenvectors[:, idx]

        # Limit number of modes if specified
        if num_modes is not None and num_modes < len(frequencies):
            frequencies = frequencies[:num_modes]
            eigenvectors = eigenvectors[:, :num_modes]

        # Normalize mode shapes to unit modal mass
        if normalize:
            modal_masses = np.diag(eigenvectors.T @ M @ eigenvectors)
            scale_factors = 1.0 / np.sqrt(modal_masses)
            eigenvectors = eigenvectors * scale_factors
            modal_masses = np.ones(len(frequencies))
        else:
            modal_masses = np.diag(eigenvectors.T @ M @ eigenvectors)

        return frequencies, eigenvectors, modal_masses

    @staticmethod
    def compute_modal_participation(
        mode_shapes: np.ndarray,
        force_distribution: np.ndarray
    ) -> np.ndarray:
        """Compute modal participation factors for a force distribution.

        Args:
            mode_shapes: Mode shape matrix [n_dof, n_modes]
            force_distribution: Force distribution vector [n_dof]

        Returns:
            Modal participation factors
        """
        # Participation = phi_i^T * f / (phi_i^T * M * phi_i)
        # For normalized modes with unit modal mass:
        participation = mode_shapes.T @ force_distribution

        return participation

    @staticmethod
    def estimate_damping_ratios(
        frequencies: np.ndarray,
        damping_type: str = 'proportional',
        alpha: float = 0.01,
        beta: float = 0.01
    ) -> np.ndarray:
        """Estimate modal damping ratios.

        Args:
            frequencies: Natural frequencies [rad/s]
            damping_type: Type of damping model
                - 'proportional': Rayleigh damping
                - 'constant': Constant damping ratio
                - 'frequency': Damping proportional to frequency
            alpha: Alpha parameter for Rayleigh damping
            beta: Beta parameter for Rayleigh damping

        Returns:
            Damping ratios
        """
        n = len(frequencies)

        if damping_type == 'constant':
            # Constant damping ratio
            zeta = np.full(n, alpha)

        elif damping_type == 'proportional':
            # Rayleigh damping: C = alpha*M + beta*K
            # Modal damping: zeta_i = (alpha/2*omega_i + beta*omega_i/2)
            zeta = 0.5 * (alpha / frequencies + beta * frequencies)

        elif damping_type == 'frequency':
            # Damping proportional to frequency
            zeta = alpha * frequencies

        else:
            raise ValueError(f"Unknown damping type: {damping_type}")

        return zeta

    @staticmethod
    def beam_modes(
        length: float,
        EI: float,
        rhoA: float,
        num_modes: int = 5,
        boundary_condition: str = 'clamped-free'
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute beam vibration modes.

        Args:
            length: Beam length [m]
            EI: Bending stiffness [N*m^2]
            rhoA: Mass per unit length [kg/m]
            num_modes: Number of modes to compute
            boundary_condition: 'clamped-free', 'pinned-pinned', 'clamped-clamped'

        Returns:
            Tuple of (frequencies, mode_shapes, x_points)
        """
        # Number of points along beam
        n_points = 100
        x = np.linspace(0, length, n_points)

        frequencies = []
        mode_shapes = []

        for i in range(1, num_modes + 1):
            if boundary_condition == 'clamped-free':
                # Cantilever beam
                beta = (2*i - 1) * np.pi / (2 * length)
                omega = beta**2 * np.sqrt(EI / (rhoA * length**4))
                phi = (np.cosh(beta * x) - np.cos(beta * x) -
                       ((np.cosh(beta * length) + np.cos(beta * length)) /
                        (np.sinh(beta * length) + np.sin(beta * length))) *
                       (np.sinh(beta * x) - np.sin(beta * x)))

            elif boundary_condition == 'pinned-pinned':
                # Simply supported beam
                beta = i * np.pi / length
                omega = beta**2 * np.sqrt(EI / (rhoA * length**4))
                phi = np.sin(beta * x)

            elif boundary_condition == 'clamped-clamped':
                # Fixed-fixed beam
                beta = (i + 0.5) * np.pi / length
                omega = beta**2 * np.sqrt(EI / (rhoA * length**4))
                phi = (np.cosh(beta * x) - np.cos(beta * x) -
                       ((np.cosh(beta * length) - np.cos(beta * length)) /
                        (np.sinh(beta * length) - np.sin(beta * length))) *
                       (np.sinh(beta * x) - np.sin(beta * x)))

            else:
                raise ValueError(f"Unknown boundary condition: {boundary_condition}")

            frequencies.append(omega)

            # Normalize mode shape
            from scipy.integrate import trapezoid
            phi = phi / np.sqrt(trapezoid(phi**2, x))
            mode_shapes.append(phi)

        return np.array(frequencies), np.array(mode_shapes), x

    @staticmethod
    def plate_modes(
        length_x: float,
        length_y: float,
        D: float,
        rho_h: float,
        num_modes: int = 9,
        boundary_condition: str = 'simply-supported'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute plate vibration modes.

        Args:
            length_x: Plate length in x [m]
            length_y: Plate length in y [m]
            D: Flexural rigidity [N*m]
            rho_h: Mass per unit area [kg/m^2]
            num_modes: Number of modes to compute
            boundary_condition: 'simply-supported', 'clamped', 'free'

        Returns:
            Tuple of (frequencies, mode_shapes_list)
        """
        frequencies = []
        mode_shapes = []

        n_points = 20
        x = np.linspace(0, length_x, n_points)
        y = np.linspace(0, length_y, n_points)
        X, Y = np.meshgrid(x, y)

        mode_count = 0
        for i in range(1, 10):
            for j in range(1, 10):
                if mode_count >= num_modes:
                    break

                if boundary_condition == 'simply-supported':
                    omega = np.pi**2 * np.sqrt(D / rho_h) * (
                        (i / length_x)**2 + (j / length_y)**2
                    )
                    phi = np.sin(i * np.pi * X / length_x) * np.sin(j * np.pi * Y / length_y)
                elif boundary_condition == 'clamped':
                    # Simplified for clamped (exact solution is more complex)
                    omega = np.pi**2 * np.sqrt(D / rho_h) * (
                        (2*i + 1)**2 / length_x**2 +
                        (2*j + 1)**2 / length_y**2
                    )
                    phi = (np.cos((2*i + 1) * np.pi * X / (2 * length_x)) -
                           np.cos((2*j + 1) * np.pi * Y / (2 * length_y)))
                else:
                    omega = np.pi**2 * np.sqrt(D / rho_h) * (
                        i**2 / length_x**2 + j**2 / length_y**2
                    )
                    phi = np.sin(i * np.pi * X / length_x) * np.sin(j * np.pi * Y / length_y)

                frequencies.append(omega)
                mode_shapes.append(phi)
                mode_count += 1

        return np.array(frequencies), mode_shapes

    @staticmethod
    def create_cantilever_beam(
        length: float,
        width: float,
        thickness: float,
        material_density: float,
        elastic_modulus: float,
        num_modes: int = 5
    ) -> FlexibleBody:
        """Create a cantilever beam flexible body.

        Args:
            length: Beam length [m]
            width: Beam width [m]
            thickness: Beam thickness [m]
            material_density: Material density [kg/m^3]
            elastic_modulus: Elastic modulus [Pa]
            num_modes: Number of modes

        Returns:
            FlexibleBody object
        """
        # Beam properties
        area = width * thickness
        I = width * thickness**3 / 12  # Second moment of area
        EI = elastic_modulus * I
        rhoA = material_density * area

        # Compute modes
        frequencies, mode_shapes, x = ModalAnalysis.beam_modes(
            length, EI, rhoA, num_modes, 'clamped-free'
        )

        # Create modal parameters
        # Mode shapes at tip (last point)
        tip_modes = mode_shapes[:, -1]

        # Extend to 3D (assuming bending in one direction)
        mode_shapes_3d = np.zeros((3, num_modes))
        mode_shapes_3d[2, :] = tip_modes  # Bending in z-direction

        modal_masses = np.ones(num_modes)  # Normalized modes
        damping_ratios = np.full(num_modes, 0.01)  # 1% damping

        modal_params = ModalParameters(
            natural_frequencies=frequencies,
            damping_ratios=damping_ratios,
            mode_shapes=mode_shapes_3d,
            modal_masses=modal_masses
        )

        # Attachment point (root of beam)
        attachment_point = np.array([length/2, 0, 0])

        return FlexibleBody(modal_params, attachment_point)

    @staticmethod
    def modal_truncation(
        frequencies: np.ndarray,
        mode_shapes: np.ndarray,
        max_frequency: Optional[float] = None,
        num_modes: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Truncate modes based on criteria.

        Args:
            frequencies: Natural frequencies [rad/s]
            mode_shapes: Mode shapes
            max_frequency: Maximum frequency to include
            num_modes: Number of modes to keep

        Returns:
            Tuple of (truncated_frequencies, truncated_mode_shapes)
        """
        if num_modes is not None:
            idx = slice(0, min(num_modes, len(frequencies)))
            return frequencies[idx], mode_shapes[:, idx]

        if max_frequency is not None:
            idx = frequencies <= max_frequency
            return frequencies[idx], mode_shapes[:, idx]

        return frequencies, mode_shapes
