"""AstroMesh reflector antenna configuration."""

import warnings
import numpy as np
from dataclasses import dataclass, field
from typing import Tuple, Optional, TYPE_CHECKING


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

    # Truss configuration (DEPRECATED - use umbrella ribs instead)
    truss_segments: int = 6  # Number of segments
    truss_radius: Optional[float] = None  # Calculated if None
    truss_segment_length: Optional[float] = None  # Calculated if None
    truss_mass: float = 0.5  # [kg]
    truss_stiffness: float = 1000.0  # [N·m/rad]
    truss_damping: float = 10.0  # [N·m·s/rad]

    # Umbrella-style ribs (NEW - umbrella design)
    ribs_count: int = 6  # Number of umbrella ribs
    rib_config: Optional['UmbrellaRibConfig'] = None  # Rib configuration

    # Hinge joint parameters (used by umbrella builder)
    hinge1_range: Tuple[float, float] = (1.3, 3.0)  # [rad] Hinge1: Hub->Link1 (-11° to 86°)
    hinge2_range: Tuple[float, float] = (3.6, 6.5)  # [rad] Hinge2: Link1->Link2 (126° to 286°)
    hinge3_range: Tuple[float, float] = (3.2, 6.5)  # [rad] Hinge3: Link2->Link3 (86° to 286°)
    hinge_ref: float = 1.5  # [rad] Reference angle for all hinges
    hinge_stiffness: float = 10.0  # [N·m/rad] - stiffness for all hinge joints
    hinge_damping: float = 20.0  # [N·m·s/rad] - damping for all hinge joints

    # Reflector mesh parameters
    reflector_center_z: float = -0.18  # [m] Z position of reflector center
    reflector_radius: float = 0.9  # [m] Radius of reflector mesh
    reflector_curvature: float = -0.3  # Parabolic curvature parameter
    reflector_adjusted_center_z: float = -0.03  # [m] Empirical adjustment for mesh Z center
    reflector_radial_segments: int = 20  # Number of radial segments for mesh
    reflector_angular_segments: int = 30  # Number of angular segments for mesh

    # Anchor point parameters
    anchor_radius: float = 0.02  # [m] Radius of anchor sphere at rib end
    anchor_mass: float = 0.01  # [kg] Mass of anchor sphere

    # Rib-end 2 DOF joint parameters (Phase 4)
    # Joint is attached to rib_0's anchor point
    rib_joint_y_range: Tuple[float, float] = (-np.pi/2, np.pi/2)  # [rad] Joint Y: Pitch [-90°, +90°]
    rib_joint_z_range: Tuple[float, float] = (-np.pi, np.pi)  # [rad] Joint Z: Yaw [-180°, 180°]
    rib_joint_y_ref: float = 0.0  # [rad] Reference angle for joint Y
    rib_joint_z_ref: float = 0.0  # [rad] Reference angle for joint Z
    rib_joint_stiffness: float = 10.0  # [N·m/rad] - stiffness for rib joints
    rib_joint_damping: float = 20.0  # [N·m·s/rad] - damping for rib joints
    rib_joint_enabled: bool = False  # Enable rib-end joints (set True to use)

    # Mesh (reflector) parameters
    mesh_rgba: Tuple[float, float, float, float] = (1.0, 0.84, 0.0, 0.3)  # Gold color with 30% transparency
    mesh_opacity: float = 0.3  # 30% transparency
    mesh_stiffness: float = 5000.0  # [N/m]
    mesh_damping: float = 50.0  # [N·s/m]

    # Tension tie parameters
    tension_tie_radius: float = 0.002  # 2mm radius
    tension_tie_density: float = 2700.0  # Aluminum [kg/m^3]

    # End effector (3 DOF joint)
    end_effector_dof: int = 3
    end_effector_mass: float = 0.3  # [kg]

    # Central hub
    hub_radius: float = 0.02  # [m] 2cm (halved from 4cm)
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

        # Initialize rib_config if not provided (umbrella design)
        if self.rib_config is None:
            # Import UmbrellaRibConfig at runtime to avoid circular dependency
            if TYPE_CHECKING:
                from .umbrella_rib import UmbrellaRibConfig
            else:
                try:
                    from .umbrella_rib import UmbrellaRibConfig
                    self.rib_config = UmbrellaRibConfig(
                        link1_length=0.3,
                        link2_length=0.3,
                        link3_length=0.3,
                    )
                except ImportError:
                    # UmbrellaRibConfig not yet implemented, set to None
                    self.rib_config = None

        # Deprecated old parameters - issue warning if set
        if hasattr(self, 'hinge_angle_range'):
            warnings.warn(
                "AstroMeshConfig.hinge_angle_range is deprecated. "
                "Use hinge1_range, hinge2_range, hinge3_range instead.",
                DeprecationWarning,
                stacklevel=2
            )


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

    def __post_init__(self):
        """Emit deprecation warning."""
        warnings.warn(
            "TrussSegmentConfig is deprecated, use UmbrellaRibConfig instead",
            DeprecationWarning,
            stacklevel=2
        )


@dataclass
class UmbrellaRibConfig:
    """Configuration for a single umbrella-style rib.

    An umbrella rib consists of 3 hinge-connected links that deploy
    radially from the hub. Structure: Hub -> Hinge1 -> Link1 -> Hinge2 -> Link2 -> Hinge3 -> Link3 -> Anchor

    Note: The actual hinge angle ranges used in MuJoCo are controlled by
    AstroMeshConfig.hinge1_range, hinge2_range, hinge3_range, not by
    the hinge*_angle_range parameters here. Those are stored for reference
    but currently not used by the builder.

    Attributes:
        link1_length: Length of first (proximal) link [m]
        link2_length: Length of second (middle) link [m]
        link3_length: Length of third (distal) link [m]

        hinge1_angle_range: Angle range for first hinge (Hub->Link1) [rad] (DEPRECATED - not used)
        hinge2_angle_range: Angle range for second hinge (Link1->Link2) [rad] (DEPRECATED - not used)
        hinge3_angle_range: Angle range for third hinge (Link2->Link3) [rad] (DEPRECATED - not used)

        link_radius: Radius/width of link cross-section [m]
        link_mass: Mass of each link [kg]
    """
    # Link dimensions
    link1_length: float = 0.375
    link2_length: float = 0.375
    link3_length: float = 0.375

    # Hinge parameters (all 3 hinges for deployment)
    hinge1_angle_range: Tuple[float, float] = (0.0, 2.5)  # [0°, 143°]
    hinge2_angle_range: Tuple[float, float] = (0.0, 2.5)  # [0°, 143°]
    hinge3_angle_range: Tuple[float, float] = (0.0, 2.5)  # [0°, 143°]

    # Link properties
    link_radius: float = 0.0025  # 0.25cm (halved from 0.5cm)
    link_mass: float = 0.1  # [kg] per link

    def __post_init__(self):
        """Validate configuration."""
        if self.link1_length <= 0 or self.link2_length <= 0 or self.link3_length <= 0:
            raise ValueError("Link lengths must be positive")

        if self.hinge1_angle_range[0] >= self.hinge1_angle_range[1]:
            raise ValueError("hinge1_angle_range must be (min_angle, max_angle) with min < max")

        if self.hinge2_angle_range[0] >= self.hinge2_angle_range[1]:
            raise ValueError("hinge2_angle_range must be (min_angle, max_angle) with min < max")

