"""Configuration for integrated space robot + AstroMesh system."""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional

from .solar_array_satellite import (
    SolarWingConfig,
    ManipulatorConfig,
    SolarArraySatellite
)
from .astromesh_config import AstroMeshConfig


@dataclass
class IntegratedSystemConfig:
    """Configuration for integrated space robot + AstroMesh system.

    This configuration combines:
    - Space robot (floating base + solar wings + manipulator)
    - AstroMesh reflector (hub + umbrella ribs + reflector mesh)

    Attributes:
        robot_config: ModelParameters for the space robot (base + solar wings + manipulator)
        astromesh_config: AstroMeshConfig for the reflector antenna

        attach_to_arm_link: Which manipulator link to attach AstroMesh hub to
                           -1 = last link (default)
                           0-N = specific link index

        hub_offset: Offset from arm end effector to AstroMesh hub center [x, y, z] in meters

        hub_orientation: Euler angles for hub orientation [roll, pitch, yaw] in radians

        disable_rib_end_joints: Disable rib-end 2 DOF joints if using arm-joint control only

        connector_joint_y_range: Range for connector joint Y (pitch) in radians
        connector_joint_z_range: Range for connector joint Z (yaw) in radians
    """
    # Sub-configurations
    robot_config: Optional[SolarArraySatellite] = None
    astromesh_config: Optional[AstroMeshConfig] = None

    # Integration parameters
    attach_to_arm_link: int = -1  # -1 = last link, 0-N = specific link
    hub_offset: Tuple[float, float, float] = (0, 0, 0)  # Offset from arm end
    hub_orientation: Tuple[float, float, float] = (0, 0, 0)  # Euler angles

    # Optional: Disable rib-end joints if using arm-joint control only
    disable_rib_end_joints: bool = False

    # Connector 2 DOF joint parameters (for coarse pointing control)
    connector_joint_y_range: Tuple[float, float] = (-np.pi/2, np.pi/2)
    connector_joint_z_range: Tuple[float, float] = (-np.pi, np.pi)

    def __post_init__(self):
        """Validate configuration."""
        if self.robot_config is None:
            raise ValueError("robot_config must be provided")

        # astromesh_config is optional for debugging
        # if self.astromesh_config is None:
        #     raise ValueError("astromesh_config must be provided")

        if self.attach_to_arm_link < -1:
            raise ValueError("attach_to_arm_link must be -1 or >= 0")
