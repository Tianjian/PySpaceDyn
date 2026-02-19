"""AstroMesh truss segment model."""

import numpy as np
from typing import List, Optional, Tuple
from dataclasses import dataclass

from .astromesh_config import TrussSegmentConfig


class TrussSegment:
    """Represents a single truss segment of AstroMesh.

    A truss segment consists of:
    - Two main links connected by hinges
    - One cross-brace for stability
    - Two hinge joints for deployment control
    """

    def __init__(self, config: TrussSegmentConfig):
        """Initialize truss segment.

        Args:
            config: TrussSegmentConfig instance
        """
        self.config = config
        self.index = config.index
        self.length = config.segment_length
        self.mass = config.segment_mass

        # Link dimensions
        self.link1_length = config.link1_length
        self.link2_length = config.link2_length
        self.link3_length = config.link3_length

        # Hinge positions (in local frame)
        self.hinge1_pos = config.hinge1_pos.copy()
        self.hinge2_pos = config.hinge2_pos.copy()

        # Joint states
        self.hinge1_angle = config.hinge_angle_range[0]  # Current angle
        self.hinge2_angle = config.hinge_angle_range[0]  # Current angle

        # Physical properties
        self.stiffness = config.hinge_stiffness
        self.damping = config.hinge_damping

        # Color
        self.color = config.color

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
        # Clamp to valid range
        min_angle, max_angle = self.config.hinge_angle_range
        self.hinge1_angle = np.clip(angle1, min_angle, max_angle)
        self.hinge2_angle = np.clip(angle2, min_angle, max_angle)

    def get_deployment_ratio(self) -> float:
        """Get deployment ratio (0 = stowed, 1 = fully deployed).

        Returns:
            Deployment ratio [0, 1]
        """
        min_angle, max_angle = self.config.hinge_angle_range
        current_angle = self.hinge1_angle
        ratio = (current_angle - min_angle) / (max_angle - min_angle)
        return np.clip(ratio, 0.0, 1.0)

    def is_fully_deployed(self, tolerance: float = 0.01) -> bool:
        """Check if segment is fully deployed.

        Args:
            tolerance: Angle tolerance [rad]

        Returns:
            True if fully deployed
        """
        _, max_angle = self.config.hinge_angle_range
        return abs(self.hinge1_angle - max_angle) < tolerance and \
               abs(self.hinge2_angle - max_angle) < tolerance

    def is_fully_stowed(self, tolerance: float = 0.01) -> bool:
        """Check if segment is fully stowed.

        Args:
            tolerance: Angle tolerance [rad]

        Returns:
            True if fully stowed
        """
        min_angle, _ = self.config.hinge_angle_range
        return abs(self.hinge1_angle - min_angle) < tolerance and \
               abs(self.hinge2_angle - min_angle) < tolerance

    def get_link_masses(self) -> Tuple[float, float, float]:
        """Calculate masses of individual links.

        Returns:
            Tuple of (link1_mass, link2_mass, link3_mass) [kg]
        """
        # Distribute total mass among three links based on length
        total_length = self.link1_length + self.link2_length + self.link3_length
        link1_mass = self.mass * (self.link1_length / total_length)
        link2_mass = self.mass * (self.link2_length / total_length)
        link3_mass = self.mass * (self.link3_length / total_length)
        return link1_mass, link2_mass, link3_mass

    def get_local_positions(self) -> List[np.ndarray]:
        """Get local positions of key points.

        Returns:
            List of [hinge1, link1_end, link2_start, hinge2] positions
        """
        positions = [
            self.hinge1_pos,  # Hinge 1
            self.hinge1_pos + np.array([self.link1_length, 0, 0]),  # Link 1 end
            self.hinge2_pos - np.array([self.link2_length, 0, 0]),  # Link 2 start
            self.hinge2_pos,  # Hinge 2
        ]
        return positions

    def __repr__(self) -> str:
        """String representation."""
        return (f"TrussSegment(index={self.index}, "
                f"hinge1={self.hinge1_angle:.2f} rad, "
                f"hinge2={self.hinge2_angle:.2f} rad, "
                f"deployment={self.get_deployment_ratio():.2%})")


class AstroMeshTruss:
    """Represents the complete truss ring of AstroMesh.

    The truss ring consists of multiple truss segments arranged in a circle.
    """

    def __init__(self, segments: List[TrussSegment], radius: float):
        """Initialize truss ring.

        Args:
            segments: List of TrussSegment objects
            radius: Radius of the truss ring [m]
        """
        self.segments = segments
        self.radius = radius
        self.num_segments = len(segments)

        # Validate segment count
        if self.num_segments < 3:
            raise ValueError("Truss ring must have at least 3 segments")

    def get_segment_angles(self) -> np.ndarray:
        """Get angles of all segments on the ring.

        Returns:
            Array of segment angles [rad]
        """
        return np.linspace(0, 2 * np.pi, self.num_segments, endpoint=False)

    def get_segment_positions(self, center: np.ndarray = np.array([0.0, 0.0, 0.0]),
                             normal: np.ndarray = np.array([0.0, 0.0, 1.0])) -> List[np.ndarray]:
        """Get center positions of all segments.

        Args:
            center: Center of the truss ring [m]
            normal: Normal vector of the ring plane

        Returns:
            List of segment center positions [m]
        """
        angles = self.get_segment_positions_angle()
        positions = []

        # Create rotation matrix from normal vector
        normal = normal / np.linalg.norm(normal)
        z_axis = np.array([0.0, 0.0, 1.0])
        if np.allclose(normal, z_axis):
            R = np.eye(3)
        elif np.allclose(normal, -z_axis):
            R = np.diag([1, -1, -1])
        else:
            # Rodrigues rotation formula
            v = np.cross(z_axis, normal)
            s = np.linalg.norm(v)
            c = np.dot(z_axis, normal)
            vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            R = np.eye(3) + vx + (vx @ vx) * ((1 - c) / (s ** 2))

        for angle in angles:
            # Position in XY plane (before rotation)
            pos = np.array([
                center[0] + self.radius * np.cos(angle),
                center[1] + self.radius * np.sin(angle),
                center[2]
            ])
            # Apply rotation
            pos = R @ pos
            positions.append(pos)

        return positions

    def get_segment_positions_angle(self) -> np.ndarray:
        """Get angular positions of segments on the ring.

        Returns:
            Array of segment angles [rad]
        """
        return self.get_segment_angles()

    def get_all_hinge_angles(self) -> List[Tuple[float, float]]:
        """Get hinge angles of all segments.

        Returns:
            List of (hinge1_angle, hinge2_angle) tuples
        """
        return [segment.get_hinge_angles() for segment in self.segments]

    def set_all_hinge_angles(self, angle: float):
        """Set all hinge angles to the same value.

        Args:
            angle: Target angle [rad]
        """
        for segment in self.segments:
            segment.set_hinge_angles(angle, angle)

    def get_overall_deployment_ratio(self) -> float:
        """Get overall deployment ratio.

        Returns:
            Average deployment ratio across all segments [0, 1]
        """
        ratios = [segment.get_deployment_ratio() for segment in self.segments]
        return np.mean(ratios)

    def is_fully_deployed(self, tolerance: float = 0.01) -> bool:
        """Check if all segments are fully deployed.

        Args:
            tolerance: Angle tolerance [rad]

        Returns:
            True if all segments are fully deployed
        """
        return all(segment.is_fully_deployed(tolerance) for segment in self.segments)

    def is_fully_stowed(self, tolerance: float = 0.01) -> bool:
        """Check if all segments are fully stowed.

        Args:
            tolerance: Angle tolerance [rad]

        Returns:
            True if all segments are fully stowed
        """
        return all(segment.is_fully_stowed(tolerance) for segment in self.segments)

    def __repr__(self) -> str:
        """String representation."""
        return (f"AstroMeshTruss(segments={self.num_segments}, "
                f"radius={self.radius:.3f}m, "
                f"deployment={self.get_overall_deployment_ratio():.2%})")
