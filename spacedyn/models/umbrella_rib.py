"""Umbrella-style rib model for AstroMesh."""

import numpy as np
from typing import Tuple

from .astromesh_config import UmbrellaRibConfig


class UmbrellaRib:
    """Represents a single umbrella-style rib with 3 hinge-connected links.

    Structure:
        Hub -> [hinge1] -> Link1 -> [hinge2] -> Link2 -> [hinge3] -> Link3 -> Anchor

    Each rib extends radially from the hub and has three deployment hinges.
    The anchor point at the end of Link3 is a fixed attachment point for the reflector mesh.
    """

    def __init__(self, config: UmbrellaRibConfig, index: int):
        """Initialize umbrella rib.

        Args:
            config: UmbrellaRibConfig instance
            index: Rib index (0 to n-1)
        """
        self.config = config
        self.index = index

        # Link lengths
        self.link1_length = config.link1_length
        self.link2_length = config.link2_length
        self.link3_length = config.link3_length

        # Joint states
        # Initialize to STOWED (folded) state: use max angle (1.5)
        # For MuJoCo hinge joints with ref=0.0:
        # - qpos=1.5: rotation = 1.5-0 = 1.5 rad (folded down)
        # - qpos=0: rotation = 0-0 = 0 rad (horizontal/deployed)
        self.hinge1_angle = config.hinge1_angle_range[1]  # Max (1.5) = stowed
        self.hinge2_angle = config.hinge2_angle_range[1]  # Max (1.5) = stowed
        self.hinge3_angle = config.hinge3_angle_range[1]  # Max (1.5) = stowed

    def get_hinge_angles(self) -> Tuple[float, float, float]:
        """Get current hinge angles.

        Returns:
            Tuple of (hinge1_angle, hinge2_angle, hinge3_angle) in radians
        """
        return self.hinge1_angle, self.hinge2_angle, self.hinge3_angle

    def set_hinge_angles(self, angle1: float, angle2: float, angle3: float):
        """Set hinge angles.

        Args:
            angle1: Angle for hinge 1 [rad]
            angle2: Angle for hinge 2 [rad]
            angle3: Angle for hinge 3 [rad]
        """
        min1, max1 = self.config.hinge1_angle_range
        min2, max2 = self.config.hinge2_angle_range
        min3, max3 = self.config.hinge3_angle_range

        self.hinge1_angle = np.clip(angle1, min1, max1)
        self.hinge2_angle = np.clip(angle2, min2, max2)
        self.hinge3_angle = np.clip(angle3, min3, max3)

    def get_deployment_ratio(self) -> float:
        """Get deployment ratio (0 = stowed, 1 = fully deployed).

        For MuJoCo hinge joints with ref=0.0:
        - qpos=1.5: rotation = 1.5 (folded/stowed)
        - qpos=0: rotation = 0 (deployed/horizontal)

        Returns:
            Deployment ratio [0, 1]
        """
        min_angle, max_angle = self.config.hinge1_angle_range
        current_angle = self.hinge1_angle
        # Invert: max_angle = stowed (1.5), min_angle = deployed (0)
        ratio = 1.0 - (current_angle - min_angle) / (max_angle - min_angle)
        return np.clip(ratio, 0.0, 1.0)

    def is_fully_deployed(self, tolerance: float = 0.01) -> bool:
        """Check if rib is fully deployed.

        Args:
            tolerance: Angle tolerance [rad]

        Returns:
            True if fully deployed
        """
        min_angle, _ = self.config.hinge1_angle_range
        return abs(self.hinge1_angle - min_angle) < tolerance  # Min (0.0) = deployed

    def is_fully_stowed(self, tolerance: float = 0.01) -> bool:
        """Check if rib is fully stowed.

        Args:
            tolerance: Angle tolerance [rad]

        Returns:
            True if fully stowed
        """
        _, max_angle = self.config.hinge1_angle_range
        return abs(self.hinge1_angle - max_angle) < tolerance  # Max (1.5) = stowed

    def get_anchor_position(self, angle_offset: float) -> Tuple[float, float, float]:
        """Calculate anchor point position in world coordinates.

        Umbrella deployment kinematics:
        - Rib extends radially in the direction of angle_offset
        - Hinge rotation causes vertical folding (Z direction)
        - Angle = 0: Rib extends horizontally (XY plane, Z=0)
        - Angle < 0: Rib folds downward in -Z direction

        Args:
            angle_offset: Radial angle in XY plane [rad] (rib's azimuth)

        Returns:
            Tuple of (x, y, z) anchor position
        """
        # Simplified model: treat 3-link chain as single straight line for anchor position
        # This is valid because the lock joint keeps link3 aligned with the deployment direction
        total_length = self.link1_length + self.link2_length + self.link3_length

        # Deployment angle (negative = folded downward)
        theta = self.hinge1_angle  # Use hinge1_angle as deployment angle

        # Calculate position in rib's local frame:
        # - Radial component (along rib direction): total_length * cos(theta)
        # - Vertical component (Z): total_length * sin(theta)
        r = total_length * np.cos(theta)
        z = total_length * np.sin(theta)

        # Transform to world coordinates:
        # - Rib direction is defined by angle_offset in XY plane
        # - Vertical folding is in Z direction (independent of angle_offset)
        x = r * np.cos(angle_offset)
        y = r * np.sin(angle_offset)

        return (x, y, z)

    def get_link_masses(self) -> Tuple[float, float, float]:
        """Get masses of individual links.

        Returns:
            Tuple of (link1_mass, link2_mass, link3_mass) [kg]
        """
        return (self.config.link_mass, self.config.link_mass, self.config.link_mass)

    def get_total_length(self) -> float:
        """Get total length of the rib.

        Returns:
            Total length [m]
        """
        return self.link1_length + self.link2_length + self.link3_length

    def __repr__(self) -> str:
        """String representation."""
        return (f"UmbrellaRib(index={self.index}, "
                f"hinge1={self.hinge1_angle:.2f} rad, "
                f"hinge2={self.hinge2_angle:.2f} rad, "
                f"hinge3={self.hinge3_angle:.2f} rad, "
                f"deployment={self.get_deployment_ratio():.2%})")
