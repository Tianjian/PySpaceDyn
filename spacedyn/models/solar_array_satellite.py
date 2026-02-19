"""Solar array satellite model with deployable wings and manipulator arm."""

import numpy as np
from typing import Optional, List, Dict
from dataclasses import dataclass, field

from .parameters import LinkParameters, JointParameters, ModelParameters
from ..orbital.attitude_dynamics import AttitudeDynamics


@dataclass
class SolarWingConfig:
    """Configuration for a solar wing assembly.
    
    Attributes:
        position: Mounting position on body [m]
        axis: "left" or "right"
        num_panels: Number of panels
        panel_length: Length of each panel [m]
        panel_width: Width of panel [m]
        panel_thickness: Panel thickness [m]
        material_density: Material density [kg/m^3]
        elastic_modulus: Elastic modulus [Pa]
        deployment_angle: Current deployment angle [rad]
        max_deployment_angle: Maximum deployment angle [rad]
        deployment_speed: Deployment speed [rad/s]
        is_flexible: Model flexible dynamics
        num_modes: Number of vibration modes
        efficiency: Solar cell efficiency
        specular_reflectance: Specular reflectance
        diffuse_reflectance: Diffuse reflectance
    """
    position: np.ndarray
    axis: str
    num_panels: int = 2
    panel_length: float = 5.0
    panel_width: float = 2.0
    panel_thickness: float = 0.02
    material_density: float = 2700.0  # Aluminum
    elastic_modulus: float = 69e9  # Aluminum
    deployment_angle: float = 0.0
    max_deployment_angle: float = np.pi / 2  # 90 degrees deployment (unfold to extend)
    deployment_speed: float = 0.05
    is_flexible: bool = False  # Use rigid panels
    num_modes: int = 5
    efficiency: float = 0.28
    specular_reflectance: float = 0.1
    diffuse_reflectance: float = 0.2
    hinge_stiffness: float = 5000.0  # Increased for better deployment force
    hinge_damping: float = 5.0  # Reduced damping for faster deployment

    def get_total_mass(self) -> float:
        """Calculate total mass of wing assembly.
        
        Returns:
            Total mass [kg]
        """
        # Panel mass (use more realistic thin panel mass)
        panel_mass = self.panel_length * self.panel_width * 3.0  # kg/m^2 for solar panels
        
        # Structure mass (hinges, supports, deployment mechanism)
        structure_mass = 5.0  # kg
        
        return self.num_panels * (panel_mass + structure_mass)
    
    def get_inertia_at_mount(self) -> np.ndarray:
        """Calculate inertia tensor at mounting point.
        
        Returns:
            3x3 inertia tensor [kg*m^2]
        """
        mass = self.get_total_mass()
        
        # Simplified as rectangular plate
        L = self.panel_length * self.num_panels
        W = self.panel_width
        
        Ix = mass * (W**2) / 12
        Iy = mass * (L**2) / 12
        Iz = mass * (L**2 + W**2) / 12
        
        return np.diag([Ix, Iy, Iz])
    
    def get_power_output(
        self,
        sun_vector: np.ndarray,
        attitude_matrix: np.ndarray,
        deployment_angle: float
    ) -> float:
        """Calculate power generation.
        
        Args:
            sun_vector: Sun direction in inertial frame (unit vector)
            attitude_matrix: Rotation matrix from body to inertial
            deployment_angle: Current deployment angle [rad]
            
        Returns:
            Power [W]
        """
        # Solar constant
        solar_constant = 1361.0  # W/m^2
        
        # Sun direction in body frame
        sun_body = attitude_matrix.T @ sun_vector
        
        # Panel normal (considering deployment angle)
        normal = np.array([np.sin(deployment_angle), 0, np.cos(deployment_angle)])
        
        # Cosine of incident angle
        cos_angle = np.dot(sun_body, normal)
        
        # No power if sun is behind panel
        if cos_angle < 0:
            return 0.0
        
        # Total area
        total_area = self.panel_length * self.panel_width * self.num_panels
        
        # Power = solar_constant * area * efficiency * cos(angle)
        power = solar_constant * total_area * self.efficiency * cos_angle
        
        return power


@dataclass
class ManipulatorConfig:
    """Configuration for manipulator arm.
    
    Attributes:
        num_joints: Number of joints (DOF)
        link_lengths: List of link lengths [m]
        link_masses: List of link masses [kg]
        joint_types: List of joint types ('R' for revolute)
        joint_axes: List of joint axes
        gripper_type: Type of end effector
        gripper_force: Gripper force [N]
        gripper_mass: Gripper mass [kg]
    """
    num_joints: int = 7
    link_lengths: List[float] = field(default_factory=lambda: [0.5, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1])
    link_masses: List[float] = field(default_factory=lambda: [5.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.5])
    joint_types: List[str] = field(default_factory=lambda: ['R'] * 7)
    joint_axes: List[np.ndarray] = field(default_factory=lambda: [
        np.array([0, 1, 0]),   # Shoulder pitch
        np.array([1, 0, 0]),   # Shoulder roll
        np.array([0, 0, 1]),   # Shoulder yaw
        np.array([1, 0, 0]),   # Elbow
        np.array([0, 1, 0]),   # Wrist pitch
        np.array([1, 0, 0]),   # Wrist roll
        np.array([0, 0, 1])    # Wrist yaw
    ])
    gripper_type: str = "parallel"
    gripper_force: float = 50.0
    gripper_mass: float = 1.0

    def __post_init__(self):
        """Validate configuration."""
        # Allow partial configurations (will be filled during creation)
        if len(self.link_lengths) != self.num_joints and self.num_joints <= 7:
            self.link_lengths = self.link_lengths[:self.num_joints] if len(self.link_lengths) > self.num_joints else self.link_lengths
        if len(self.link_masses) != self.num_joints and self.num_joints <= 7:
            self.link_masses = self.link_masses[:self.num_joints] if len(self.link_masses) > self.num_joints else self.link_masses
        if len(self.joint_types) != self.num_joints:
            self.joint_types = self.joint_types[:self.num_joints] if len(self.joint_types) > self.num_joints else self.joint_types
        if len(self.joint_axes) != self.num_joints:
            self.joint_axes = self.joint_axes[:self.num_joints] if len(self.joint_axes) > self.num_joints else self.joint_axes

    def create_link_params(self) -> List[LinkParameters]:
        """Create list of link parameters.

        Returns:
            List of LinkParameters
        """
        link_params = []
        for i in range(self.num_joints):
            # Simplified inertia as diagonal matrix
            inertia = np.diag([
                0.1 * self.link_masses[i],
                0.1 * self.link_masses[i],
                0.1 * self.link_masses[i]
            ])

            # Center of mass along Z axis (matching MuJoCo geometry orientation)
            # Link extends along Z direction in its local frame
            link_params.append(LinkParameters(
                mass=self.link_masses[i],
                inertia=inertia,
                center_of_mass=np.array([0, 0, self.link_lengths[i] / 2]),
                length=self.link_lengths[i],
                name=f"link_{i}"
            ))

        return link_params
    
    def create_joint_params(self, mount_position: np.ndarray = None) -> List[JointParameters]:
        """Create list of joint parameters.

        Args:
            mount_position: Position where arm is mounted on body [m]

        Returns:
            List of JointParameters
        """
        if mount_position is None:
            mount_position = np.array([0.05, 0.10, -0.20])  # Default: vertex position

        joint_params = []
        positions = [mount_position]

        # Accumulate positions along Z axis (matching MuJoCo geometry orientation)
        # When folded, links extend along -Z direction
        for i in range(1, self.num_joints):
            pos = positions[-1] + np.array([0, 0, -self.link_lengths[i-1]])  # Along -Z direction
            positions.append(pos)

        for i in range(self.num_joints):
            joint_params.append(JointParameters(
                joint_type=self.joint_types[i],
                axis=self.joint_axes[i],
                position=positions[i],
                limits=(-np.pi, np.pi),  # -180° to 180° for full range of motion
                name=f"joint_{i}"
            ))

        return joint_params

    def get_folded_joint_angles(self) -> List[float]:
        """Get joint angles for folded state (arm folded against body).

        Returns:
            List of joint angles [rad]
        """
        # All joints at π (180°) to fold arm against body
        # With Y-axis rotation joints:
        # - At π: link extends in -Z direction (parallel to 40cm Z-edge, hugging the 40cm×10cm face)
        # - At π/2: link extends in +X direction (away from body, extended)
        return [np.pi] * self.num_joints
    
    def get_total_mass(self) -> float:
        """Calculate total manipulator mass.
        
        Returns:
            Total mass [kg]
        """
        return sum(self.link_masses) + self.gripper_mass


class SolarArraySatellite:
    """Satellite with deployable solar arrays and optional manipulator arm."""
    
    def __init__(
        self,
        body_params: LinkParameters,
        left_wing: Optional[SolarWingConfig] = None,
        right_wing: Optional[SolarWingConfig] = None,
        manipulator: Optional[ManipulatorConfig] = None
    ):
        """
        Initialize satellite model.
        
        Args:
            body_params: Satellite body parameters
            left_wing: Left wing configuration (None = no left wing)
            right_wing: Right wing configuration (None = no right wing)
            manipulator: Manipulator configuration (None = no arm)
        """
        self.body_params = body_params
        self.left_wing = left_wing
        self.right_wing = right_wing
        self.manipulator = manipulator
        
        # Compute system parameters
        self._compute_system_parameters()
    
    def _compute_system_parameters(self):
        """Compute total system mass and inertia."""
        # Base mass
        total_mass = self.body_params.mass
        total_inertia = self.body_params.inertia.copy()
        
        # Add wings
        for wing in [self.left_wing, self.right_wing]:
            if wing is not None:
                wing_mass = wing.get_total_mass()
                total_mass += wing_mass
        
        # Add manipulator
        if self.manipulator is not None:
            total_mass += self.manipulator.get_total_mass()
        
        self.total_mass = total_mass
        self.total_inertia = total_inertia
    
    def to_model_parameters(self) -> ModelParameters:
        """Convert to MuJoCo-compatible ModelParameters.
        
        Returns:
            ModelParameters instance
        """
        # Prepare link and joint lists
        link_params = []
        joint_params = []
        
        # Add manipulator links
        if self.manipulator is not None:
            link_params.extend(self.manipulator.create_link_params())
            
            # Mount position for arm
            mount_pos = np.array([0.5, 0, 0.5])
            joint_params.extend(self.manipulator.create_joint_params(mount_pos))
        
        # Build connectivity
        if self.manipulator is None:
            num_links = 0
            connectivity = np.array([-1])  # Base link only
            end_effectors = []
        else:
            num_links = self.manipulator.num_joints
            # Simplified: all links in series
            connectivity = np.array([-1] + list(range(num_links - 1)))
            end_effectors = [num_links - 1]
        
        model_params = ModelParameters(
            num_links=num_links,
            link_params=link_params,
            joint_params=joint_params,
            connectivity=connectivity,
            end_effectors=end_effectors,
            base_params=self.body_params
        )
        
        # Attach extra attributes (not in standard ModelParameters)
        model_params.solar_wings = [w for w in [self.left_wing, self.right_wing] if w is not None]
        model_params.manipulator_config = self.manipulator
        
        return model_params
    
    def compute_power_generation(
        self,
        sun_vector: np.ndarray,
        attitude: np.ndarray,
        wing_angles: Dict[str, float] = None
    ) -> float:
        """
        Compute total power generation.
        
        Args:
            sun_vector: Sun direction in ECI frame (unit vector)
            attitude: Attitude quaternion [qw, qx, qy, qz]
            wing_angles: Solar wing deployment angles {'left': angle, 'right': angle}
            
        Returns:
            Total power [W]
        """
        # Convert quaternion to rotation matrix
        R = AttitudeDynamics.quaternion_to_rotation_matrix(attitude)
        
        total_power = 0.0
        
        if wing_angles is None:
            wing_angles = {}
            if self.left_wing is not None:
                wing_angles['left'] = self.left_wing.deployment_angle
            if self.right_wing is not None:
                wing_angles['right'] = self.right_wing.deployment_angle
        
        # Left wing power
        if self.left_wing is not None:
            left_angle = wing_angles.get('left', self.left_wing.deployment_angle)
            total_power += self.left_wing.get_power_output(
                sun_vector, R, left_angle
            )
        
        # Right wing power
        if self.right_wing is not None:
            right_angle = wing_angles.get('right', self.right_wing.deployment_angle)
            total_power += self.right_wing.get_power_output(
                sun_vector, R, right_angle
            )
        
        return total_power
    
    def compute_center_of_mass(
        self,
        wing_angles: Dict[str, float] = None,
        arm_config: np.ndarray = None
    ) -> np.ndarray:
        """
        Compute center of mass for current configuration.
        
        Args:
            wing_angles: Solar wing deployment angles
            arm_config: Manipulator joint angles
            
        Returns:
            Center of mass position [m]
        """
        # Base center of mass (assume at origin)
        cm_body = self.body_params.center_of_mass
        mass_body = self.body_params.mass
        
        # Total CM
        total_cm = mass_body * cm_body
        total_mass = mass_body
        
        # Add wing contributions
        if wing_angles is None:
            wing_angles = {}
        
        for wing, axis in [(self.left_wing, -1), (self.right_wing, 1)]:
            if wing is not None:
                angle = wing_angles.get(axis, wing.deployment_angle)
                # Simplified: wing center at deployment angle
                wing_pos = wing.position + np.array([
                    wing.panel_length * wing.num_panels * 0.5 * np.sin(angle),
                    0,
                    0
                ])
                wing_mass = wing.get_total_mass()
                total_cm += wing_mass * wing_pos
                total_mass += wing_mass
        
        # Add manipulator contribution (simplified)
        if self.manipulator is not None and arm_config is not None:
            arm_mass = self.manipulator.get_total_mass()
            # Simplified: assume arm center at mid-reach
            arm_pos = np.array([0.5 + 1.0, 0, 0.5])
            total_cm += arm_mass * arm_pos
            total_mass += arm_mass
        
        return total_cm / total_mass


# Helper functions to create common configurations

def create_simple_solar_satellite(
    body_mass: float = 100.0,
    has_left_wing: bool = False,
    has_right_wing: bool = False
) -> SolarArraySatellite:
    """Create a simple satellite with optional solar wings.
    
    Args:
        body_mass: Satellite body mass [kg]
        has_left_wing: Whether to include left wing (default: False)
        has_right_wing: Whether to include right wing (default: False)
        
    Returns:
        SolarArraySatellite instance
    """
    # Body parameters (cube)
    body = LinkParameters(
        mass=body_mass,
        inertia=np.diag([20.0, 20.0, 20.0]),
        center_of_mass=np.zeros(3),
        length=1.0,
        name="body"
    )
    
    # Wing configurations
    # Each wing has 8 panels of 40cm x 20cm, hinged together
    # Mount hinge on the 40cm long edge (along Z axis)
    # The 40cm edges run along Z axis at Y = +/-0.10
    # Left wing at [+0.05, +0.10, 0]
    # Right wing at [-0.05, -0.10, 0]
    left_wing = SolarWingConfig(
        position=np.array([0.05, 0.10, 0]),  # Left wing at [+0.05, +0.10, 0]
        axis="left",
        num_panels=8,     # 8 panels hinged together (expanded for extended solar array)
        panel_length=0.4,  # 40cm length (along Z axis)
        panel_width=0.2   # 20cm width
    ) if has_left_wing else None

    right_wing = SolarWingConfig(
        position=np.array([-0.05, -0.10, 0]),   # Right wing at [-0.05, -0.10, 0]
        axis="right",
        num_panels=8,     # 8 panels hinged together (expanded for extended solar array)
        panel_length=0.4,  # 40cm length (along Z axis)
        panel_width=0.2   # 20cm width
    ) if has_right_wing else None
    
    return SolarArraySatellite(body, left_wing, right_wing)


def create_space_robot_with_solar_wings(
    body_mass: float = 100.0,
    arm_dof: int = 7,
    has_solar_wings: bool = True
) -> SolarArraySatellite:
    """Create a space robot with solar wings and manipulator arm.
    
    Args:
        body_mass: Satellite body mass [kg]
        arm_dof: Number of arm DOF
        has_solar_wings: Whether to include solar wings
        
    Returns:
        SolarArraySatellite instance
    """
    # Body parameters
    body = LinkParameters(
        mass=body_mass,
        inertia=np.diag([20.0, 20.0, 20.0]),
        center_of_mass=np.zeros(3),
        length=1.0,
        name="body"
    )
    
    # Manipulator configuration
    manipulator = ManipulatorConfig(
        num_joints=arm_dof,
        link_lengths=[0.35, 0.30, 0.25, 0.20, 0.15, 0.12, 0.10][:arm_dof],  # Max 35cm per link
        link_masses=[5.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.5][:arm_dof],
        joint_types=['R'] * arm_dof,
        # All joints rotate around Y axis
        # When folded (angle=π): link extends in +Y direction (parallel to 40cm Z-edge)
        # When extended (angle=0): link extends in +X direction
        joint_axes=[
            np.array([0, 1, 0]),   # Joint 0: Y-axis rotation
            np.array([0, 1, 0]),   # Joint 1: Y-axis rotation
            np.array([0, 1, 0]),   # Joint 2: Y-axis rotation
            np.array([0, 1, 0]),   # Joint 3: Y-axis rotation
            np.array([0, 1, 0]),   # Joint 4: Y-axis rotation
            np.array([0, 1, 0]),   # Joint 5: Y-axis rotation
            np.array([0, 1, 0])    # Joint 6: Y-axis rotation
        ][:arm_dof]
    )
    
    # Solar wings
    # Body dimensions: 10cm (X) × 20cm (Y) × 40cm (Z)
    # The 40cm edges are along Z axis at Y = +/-0.10
    # Left wing at [+0.05, +0.10, 0]
    # Right wing at [-0.05, -0.10, 0]
    left_wing = SolarWingConfig(
        position=np.array([0.05, 0.10, 0]),  # Left wing at [+0.05, +0.10, 0]
        axis="left",
        num_panels=8,     # 8 panels hinged together (expanded for extended solar array)
        panel_length=0.4,  # 40cm length (along Z axis)
        panel_width=0.2   # 20cm width
    ) if has_solar_wings else None

    right_wing = SolarWingConfig(
        position=np.array([-0.05, -0.10, 0]),   # Right wing at [-0.05, -0.10, 0]
        axis="right",
        num_panels=8,     # 8 panels hinged together (expanded for extended solar array)
        panel_length=0.4,  # 40cm length (along Z axis)
        panel_width=0.2   # 20cm width
    ) if has_solar_wings else None
    
    return SolarArraySatellite(body, left_wing, right_wing, manipulator)
