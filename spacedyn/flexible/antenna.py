"""Antenna model."""

import numpy as np
from typing import Tuple, Optional
from .flexible_body import FlexibleBody, ModalParameters
from .modal_analysis import ModalAnalysis


class Antenna:
    """Antenna with flexible dynamics."""

    def __init__(
        self,
        diameter: float,
        focal_length: float,
        thickness: float,
        mass: float,
        num_modes: int = 5,
        material_density: float = 2700.0,
        elastic_modulus: float = 69e9
    ):
        """Initialize antenna.

        Args:
            diameter: Antenna diameter [m]
            focal_length: Focal length [m]
            thickness: Reflector thickness [m]
            mass: Antenna mass [kg]
            num_modes: Number of modes
            material_density: Material density [kg/m^3]
            elastic_modulus: Elastic modulus [Pa]
        """
        self.diameter = diameter
        self.focal_length = focal_length
        self.thickness = thickness
        self.mass = mass

        # Approximate as cantilever beam for flexibility
        # In reality, antenna has shell modes
        effective_length = diameter
        effective_width = diameter
        effective_thickness = thickness

        # Create flexible body
        self.flexible_body = ModalAnalysis.create_cantilever_beam(
            length=effective_length,
            width=effective_width,
            thickness=effective_thickness,
            material_density=material_density,
            elastic_modulus=elastic_modulus,
            num_modes=num_modes
        )

    def compute_gain(
        self,
        frequency: float,
        deflection: np.ndarray = None
    ) -> float:
        """Compute antenna gain considering deflection.

        Args:
            frequency: Operating frequency [Hz]
            deflection: Tip deflection [m]

        Returns:
            Antenna gain [dBi]
        """
        if deflection is None:
            deflection = self.flexible_body.compute_displacement()

        # Ideal gain for parabolic dish
        c = 3e8  # Speed of light
        wavelength = c / frequency
        area = np.pi * (self.diameter / 2)**2

        ideal_gain = 4 * np.pi * area / wavelength**2
        ideal_gain_dbi = 10 * np.log10(ideal_gain)

        # Degradation due to deflection (phase error)
        deflection_mag = np.linalg.norm(deflection)
        if deflection_mag > 0:
            phase_error = 2 * np.pi * deflection_mag / wavelength
            efficiency = np.sinc(phase_error / np.pi)**2
        else:
            efficiency = 1.0

        return ideal_gain_dbi + 10 * np.log10(efficiency)

    def compute_pointing_error(
        self,
        deflection: np.ndarray = None
    ) -> Tuple[float, float]:
        """Compute pointing error due to flexibility.

        Args:
            deflection: Tip deflection [m]

        Returns:
            Tuple of (azimuth_error, elevation_error) [rad]
        """
        if deflection is None:
            deflection = self.flexible_body.compute_displacement()

        # Pointing error is small angle approximation
        x, y, z = deflection
        length = self.focal_length

        azimuth_error = np.arctan(y / length) if length > 0 else 0
        elevation_error = np.arctan(x / length) if length > 0 else 0

        return azimuth_error, elevation_error

    def get_boresight_direction(
        self,
        base_attitude: np.ndarray,
        deflection: np.ndarray = None
    ) -> np.ndarray:
        """Get boresight direction considering flexibility.

        Args:
            base_attitude: Base attitude rotation matrix
            deflection: Tip deflection [m]

        Returns:
            Boresight unit vector in inertial frame
        """
        if deflection is None:
            deflection = self.flexible_body.compute_displacement()

        # Nominal boresight (body +x)
        nominal = np.array([1, 0, 0])

        # Deflection causes pointing shift
        if self.focal_length > 0:
            pointing_shift = deflection / self.focal_length
            boresight_body = nominal + pointing_shift
        else:
            boresight_body = nominal

        # Normalize
        boresight_body = boresight_body / np.linalg.norm(boresight_body)

        # Transform to inertial frame
        boresight_inertial = base_attitude @ boresight_body

        return boresight_inertial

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
