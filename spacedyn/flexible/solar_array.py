"""Solar array model."""

import numpy as np
from typing import Tuple, Optional
from .flexible_body import FlexibleBody, ModalParameters
from .modal_analysis import ModalAnalysis


class SolarArray:
    """Solar array with flexible dynamics."""

    def __init__(
        self,
        length: float,
        width: float,
        thickness: float,
        num_panels: int = 2,
        num_modes: int = 5,
        material_density: float = 2700.0,  # Aluminum
        elastic_modulus: float = 69e9  # Aluminum
    ):
        """Initialize solar array.

        Args:
            length: Array length [m]
            width: Array width [m]
            thickness: Panel thickness [m]
            num_panels: Number of panels
            num_modes: Number of modes to model
            material_density: Material density [kg/m^3]
            elastic_modulus: Elastic modulus [Pa]
        """
        self.length = length
        self.width = width
        self.thickness = thickness
        self.num_panels = num_panels

        # Compute mass and stiffness
        self.area = length * width
        self.volume = self.area * thickness
        self.mass = material_density * self.volume

        # Create flexible body
        self.flexible_body = ModalAnalysis.create_cantilever_beam(
            length=length,
            width=width,
            thickness=thickness,
            material_density=material_density,
            elastic_modulus=elastic_modulus,
            num_modes=num_modes
        )

        # Solar parameters
        self.efficiency = 0.28  # 28% efficiency
        self.area_per_panel = self.area / num_panels

    def compute_power(
        self,
        sun_vector: np.ndarray,
        attitude_matrix: np.ndarray
    ) -> float:
        """Compute power generation.

        Args:
            sun_vector: Unit vector to sun in inertial frame
            attitude_matrix: Rotation matrix from body to inertial

        Returns:
            Power [W]
        """
        # Solar constant
        solar_constant = 1361.0  # W/m^2

        # Sun direction in body frame
        sun_body = attitude_matrix.T @ sun_vector

        # Normal vector of array (assume +z direction)
        normal = np.array([0, 0, 1])

        # Cosine of angle between sun and normal
        cos_angle = np.dot(sun_body, normal)

        # No power if sun is behind array
        if cos_angle < 0:
            return 0.0

        # Power = solar_constant * area * efficiency * cos(angle)
        power = solar_constant * self.area * self.efficiency * cos_angle

        return power

    def get_tip_position(self, base_position: np.ndarray, base_attitude: np.ndarray) -> np.ndarray:
        """Get tip position considering flexibility.

        Args:
            base_position: Base position [m]
            base_attitude: Rotation matrix

        Returns:
            Tip position [m]
        """
        # Rigid tip position
        rigid_tip = base_position + base_attitude @ np.array([self.length, 0, 0])

        # Flexible deflection
        deflection = self.flexible_body.compute_displacement()
        flexible_tip = base_attitude @ deflection

        return rigid_tip + flexible_tip

    def propagate(self, dt: float, external_forces: np.ndarray = None):
        """Propagate flexible dynamics.

        Args:
            dt: Time step [s]
            external_forces: External forces at tip [N]
        """
        self.flexible_body.propagate(dt, external_forces)

    def get_modal_energy(self) -> Tuple[float, float]:
        """Get modal energy.

        Returns:
            Tuple of (kinetic, potential) energy
        """
        return self.flexible_body.get_modal_energy()

    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get flexible body state."""
        return self.flexible_body.get_state()
