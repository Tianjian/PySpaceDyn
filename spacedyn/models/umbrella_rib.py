"""Umbrella-style rib model for AstroMesh."""

import numpy as np
from typing import Tuple

from .astromesh_config import UmbrellaRibConfig


class UmbrellaRib:
    """Represents a single umbrella-style rib with 3 hinge-connected links.

    Structure:
        Hub -> [hinge1] -> Link1 -> [hinge2] -> Link2 -> [lock] -> Link3 -> Anchor

    Each rib extends radially from the hub and has two deployment hinges
    plus a locking mechanism at the end.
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
        self.hinge1_angle = config.hinge1_angle_range[0]
        self.hinge2_angle = config.hinge2_angle_range[0]
        self.lock_angle = 0.0  # Initial unlocked position

    def get_hinge_angles(self) -> Tuple[float, float]:
        """Get current hinge angles.

        Returns:
            Tuple of (hinge1_angle, hinge2_angle) in radians
        """
        return self.hinge1_angle, self.hinge2_angle

    def set_hinge_angles(self, angle1: float, angle2: float):
        """Set hinge angles.

        Args:
            angle1: Angle for hinge 1 [rad]
            angle2: Angle for hinge 2 [rad]
        """
        min1, max1 = self.config.hinge1_angle_range
        min2, max2 = self.config.hinge2_angle_range

        self.hinge1_angle = np.clip(angle1, min1, max1)
        self.hinge2_angle = np.clip(angle2, min2, max2)

    def get_deployment_ratio(self) -> float:
        """Get deployment ratio (0 = stowed, 1 = fully deployed).

        Returns:
            Deployment ratio [0, 1]
        """
        min_angle, max_angle = self.config.hinge1_angle_range
        current_angle = self.hinge1_angle
        ratio = (current_angle - min_angle) / (max_angle - min_angle)
        return np.clip(ratio, 0.0, 1.0)

    def is_fully_deployed(self, tolerance: float = 0.01) -> bool:
        """Check if rib is fully deployed.

        Args:
            tolerance: Angle tolerance [rad]

        Returns:
            True if fully deployed
        """
        _, max_angle = self.config.hinge1_angle_range
        return abs(self.hinge1_angle - max_angle) < tolerance

    def is_fully_stowed(self, tolerance: float = 0.01) -> bool:
        """Check if rib is fully stowed.

        Args:
            tolerance: Angle tolerance [rad]

        Returns:
            True if fully stowed
        """
        min_angle, _ = self.config.hinge1_angle_range
        return abs(self.hinge1_angle - min_angle) < tolerance

    def get_anchor_position(self, angle_offset: float) -> Tuple[float, float, float]:
        """Calculate anchor point position in world coordinates.

        Uses forward kinematics for the 3-link chain. Assumes planar deployment
        in the XY plane with Z=0.

        Args:
            angle_offset: Angular offset of this rib from X-axis [rad]

        Returns:
            Tuple of (x, y, z) anchor position
        """
        # Forward kinematics for 3-link chain
        theta1 = self.hinge1_angle
        theta2 = self.hinge2_angle

        # Link positions in local frame (2D simplification)
        x1 = self.link1_length * np.cos(theta1)
        y1 = self.link1_length * np.sin(theta1)

        x2 = x1 + self.link2_length * np.cos(theta1 + theta2)
        y2 = y1 + self.link2_length * np.sin(theta1 + theta2)

        # Anchor point (end of link3, assumes lock_joint keeps link3 straight)
        x3 = x2 + self.link3_length * np.cos(theta1 + theta2)
        y3 = y2 + self.link3_length * np.sin(theta1 + theta2)

        # Rotate to world frame (around Z axis)
        x_world = x3 * np.cos(angle_offset) - y3 * np.sin(angle_offset)
        y_world = x3 * np.sin(angle_offset) + y3 * np.cos(angle_offset)
        z_world = 0.0  # Planar deployment

        return (x_world, y_world, z_world)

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
                f"deployment={self.get_deployment_ratio():.2%})")
