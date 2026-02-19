"""AstroMesh reflector antenna configuration."""

import numpy as np
from dataclasses import dataclass, field
from typing import Tuple, Optional


@dataclass
class AstroMeshConfig:
    """Configuration for AstroMesh reflector antenna.

    Attributes:
        reflector_major_axis: Major axis length of elliptical reflector [m]
        reflector_minor_axis: Minor axis length of elliptical reflector [m]
        truss_segments: Number of truss segments in the peripheral ring
        truss_radius: Radius of truss ring (average of major/minor axes)
        truss_segment_length: Length of each truss segment [m]
        truss_mass: Mass of each truss segment [kg]
        truss_stiffness: Stiffness of truss joints [N·m/rad]
        truss_damping: Damping of truss joints [N·m·s/rad]

        hinge_axis_range: Angle range for truss hinge joints [rad]
        hinge_stiffness: Stiffness of hinge joints [N·m/rad]
        hinge_damping: Damping of hinge joints [N·m·s/rad]

        mesh_rgba: RGBA color of reflector mesh [0-1]
        mesh_opacity: Opacity of reflector mesh [0-1]
        mesh_stiffness: Stiffness of mesh tension ties [N/m]
        mesh_damping: Damping of mesh tension ties [N·s/m]

        tension_tie_radius: Radius of tension tie cables [m]
        tension_tie_density: Density of tie material [kg/m^3]

        end_effector_dof: Number of DOF at end effector (default: 3)
        end_effector_mass: Mass of end effector hub [kg]

        hub_radius: Radius of central hub [m]
        hub_mass: Mass of central hub [kg]

        deployment_duration: Duration of truss deployment [s]
        mesh_tension_duration: Duration of mesh tensioning [s]
    """
    # Reflector dimensions
    reflector_major_axis: float = 1.2  # Long axis [m]
    reflector_minor_axis: float = 0.6  # Short axis [m]

    # Truss configuration
    truss_segments: int = 6  # Number of segments
    truss_radius: Optional[float] = None  # Calculated if None
    truss_segment_length: Optional[float] = None  # Calculated if None
    truss_mass: float = 0.5  # [kg]
    truss_stiffness: float = 1000.0  # [N·m/rad]
    truss_damping: float = 10.0  # [N·m·s/rad]

    # Hinge joint parameters
    hinge_angle_range: Tuple[float, float] = (0.0, np.pi)  # [rad]
    hinge_stiffness: float = 10.0  # [N·m/rad] - reduced for stability
    hinge_damping: float = 50.0  # [N·m·s/rad] - increased for stability

    # Mesh (reflector) parameters
    mesh_rgba: Tuple[float, float, float, float] = (0.7, 0.7, 0.8, 0.5)
    mesh_opacity: float = 0.5  # Semi-transparent
    mesh_stiffness: float = 5000.0  # [N/m]
    mesh_damping: float = 50.0  # [N·s/m]

    # Tension tie parameters
    tension_tie_radius: float = 0.002  # 2mm radius
    tension_tie_density: float = 2700.0  # Aluminum [kg/m^3]

    # End effector (3 DOF joint)
    end_effector_dof: int = 3
    end_effector_mass: float = 0.3  # [kg]

    # Central hub
    hub_radius: float = 0.05  # [m]
    hub_mass: float = 0.2  # [kg]

    # Deployment timing
    deployment_duration: float = 10.0  # [s]
    mesh_tension_duration: float = 3.0  # [s]

    def __post_init__(self):
        """Calculate derived parameters."""
        if self.truss_radius is None:
            # Use average of semi-axes as approximate radius
            self.truss_radius = (self.reflector_major_axis + self.reflector_minor_axis) / 4.0

        if self.truss_segment_length is None:
            # Circumference / number of segments
            circumference = 2 * np.pi * self.truss_radius
            self.truss_segment_length = circumference / self.truss_segments


@dataclass
class TrussSegmentConfig:
    """Configuration for a single truss segment.

    Attributes:
        index: Segment index (0 to n-1)
        segment_length: Length of the segment [m]
        segment_radius: Radius/width of the segment [m]
        segment_mass: Mass of the segment [kg]

        link1_length: Length of first link [m]
        link2_length: Length of second link [m]
        link3_length: Length of third link (cross-brace) [m]

        hinge1_pos: Position of first hinge [local]
        hinge2_pos: Position of second hinge [local]

        hinge_angle_range: Range of hinge angle [rad]
        hinge_stiffness: Stiffness of hinges [N·m/rad]
        hinge_damping: Damping of hinges [N·m·s/rad]

        color: RGBA color of the segment
    """
    index: int
    segment_length: float
    segment_radius: float = 0.02  # 2cm
    segment_mass: float = 0.5

    # Three-link structure
    link1_length: float = 0.3  # [m]
    link2_length: float = 0.3  # [m]
    link3_length: float = 0.4  # [m]

    # Hinge positions (relative to segment center)
    hinge1_pos: np.ndarray = field(default_factory=lambda: np.array([-0.15, 0.0, 0.0]))
    hinge2_pos: np.ndarray = field(default_factory=lambda: np.array([0.15, 0.0, 0.0]))

    hinge_angle_range: Tuple[float, float] = (0.0, np.pi)  # [rad]
    hinge_stiffness: float = 10.0  # [N·m/rad]
    hinge_damping: float = 50.0  # [N·m·s/rad]

    color: Tuple[float, float, float, float] = (0.3, 0.3, 0.3, 1.0)
