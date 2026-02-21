"""MuJoCo model builder for solar array satellites."""

import numpy as np
from typing import Optional, TYPE_CHECKING

try:
    import mujoco
    MUJOCO_AVAILABLE = True
except ImportError:
    MUJOCO_AVAILABLE = False
    if TYPE_CHECKING:
        import mujoco

from ..models.solar_array_satellite import (
    SolarWingConfig,
    ManipulatorConfig,
    SolarArraySatellite
)
from ..models.astromesh_config import AstroMeshConfig, UmbrellaRibConfig
from .builder import MujocoModelBuilder


class SolarArrayMuJoCoBuilder(MujocoModelBuilder):
    """Extended MuJoCo builder for satellites with solar arrays."""
    
    def __init__(self, model_params, include_astromesh: bool = False,
                 astromesh_offset: float = 2.0):
        """
        Initialize builder with solar array satellite model.

        Args:
            model_params: ModelParameters (should have solar_wings attribute)
            include_astromesh: Whether to include AstroMesh system
            astromesh_offset: Z-axis offset for AstroMesh from satellite body [m]
        """
        super().__init__(model_params)
        self.satellite_config = getattr(model_params, 'solar_wings', [])
        self.manipulator_config = getattr(model_params, 'manipulator_config', None)
        self.include_astromesh = include_astromesh
        self.astromesh_offset = astromesh_offset
        self.initial_joint_positions = {}
    
    def _add_base_body(self):
        """Add the floating base body with 16U CubeSat dimensions and coordinate axes."""
        lp = self.model_params

        self.xml_parts.append('    <body name="base" pos="0 0 0">')

        # Add free joint for 6-DOF floating base
        self.xml_parts.append('      <freejoint/>')

        # Add base geometry - 16U CubeSat: 10cm x 20cm x 40cm
        # Size is half-extents
        if lp.base_params.mass > 0:
            half_x = 0.05  # 10cm / 2
            half_y = 0.10  # 20cm / 2
            half_z = 0.20  # 40cm / 2
            self.xml_parts.append(
                f'      <geom name="base_geom" type="box" '
                f'size="{half_x} {half_y} {half_z}" mass="{lp.base_params.mass}" '
                f'material="body_mat"/>'
            )

        # Add coordinate axes visualization on the body using box geoms
        # X axis (red) - points along body's +X direction
        self.xml_parts.append('      <body name="x_axis_body" pos="0.06 0 0">')
        self.xml_parts.append('        <geom name="base_x_axis" type="box" size="0.08 0.005 0.005" pos="0.04 0 0" rgba="1 0 0 1"/>')
        self.xml_parts.append('      </body>')

        # Y axis (green) - points along body's +Y direction
        self.xml_parts.append('      <body name="y_axis_body" pos="0 0.11 0">')
        self.xml_parts.append('        <geom name="base_y_axis" type="box" size="0.005 0.08 0.005" pos="0 0.04 0" rgba="0 1 0 1"/>')
        self.xml_parts.append('      </body>')

        # Z axis (blue) - points along body's +Z direction
        self.xml_parts.append('      <body name="z_axis_body" pos="0 0 0.21">')
        self.xml_parts.append('        <geom name="base_z_axis" type="box" size="0.005 0.005 0.08" pos="0 0 0.04" rgba="0 0 1 1"/>')
        self.xml_parts.append('      </body>')

        # Add reference frames for links
        for i in range(lp.num_links):
            self.xml_parts.append(
                f'      <body name="link{i}_parent" pos="{lp.link_params[i].center_of_mass[0]} '
                f'{lp.link_params[i].center_of_mass[1]} {lp.link_params[i].center_of_mass[2]}">'
            )
            self.xml_parts.append(f'      </body>')

        self.xml_parts.append('    </body>')
    
    def _add_world(self):
        """Add world body with solar wings."""
        # We'll override the default _add_world to properly nest solar wings
        self.xml_parts.append('  <worldbody>')

        # Add lighting for better visibility
        self._add_lighting()

        # Add base body (floating base)
        self._add_base_body()

        # Add solar wings as children of base body
        # We need to insert wings before closing the base body tag
        if self.xml_parts and self.xml_parts[-1] == '    </body>':
            self.xml_parts.pop()

        # Add solar wings
        for i, wing in enumerate(self.satellite_config):
            self._add_solar_wing(wing, i)

        # Add manipulator links (if any) - as chain structure
        # Only add the first link, which will recursively add subsequent links
        if self.model_params.num_links > 0:
            self._add_manipulator_chain(0)

        # Close base body
        self.xml_parts.append('    </body>')

        # Add AstroMesh system as separate body (if enabled)
        if self.include_astromesh:
            self._add_astromesh_system()

        # Close worldbody
        self.xml_parts.append('  </worldbody>')

    def _add_lighting(self):
        """Add light sources to the scene."""
        # Headlight (attached to camera)
        self.xml_parts.append('    <light directional="false" diffuse="1.0 1.0 1.0" specular="0.4 0.4 0.4" pos="0 0 5"/>')

        # Ambient light
        self.xml_parts.append('    <light directional="false" diffuse="0.3 0.3 0.3" specular="0 0 0" pos="-2 2 3"/>')

        # Directional light (sun-like)
        self.xml_parts.append('    <light directional="true" diffuse="0.8 0.8 0.8" specular="0.5 0.5 0.5" dir="1 0 -0.5" castshadow="true"/>')

    def _build_xml(self) -> str:
        """Build complete MuJoCo XML string."""
        self.xml_parts = []

        # Initialize empty list for reflector mesh assets
        self._reflector_mesh_assets = []

        # XML header
        self._add_header()

        # Compiler options
        self._add_compiler()

        # Options
        self._add_options()

        # Default settings
        self._add_defaults()

        # Camera settings (for better viewing distance)
        self._add_visual()

        # World body (this will collect reflector mesh assets)
        self._add_world()

        # Assets (materials, textures) - add after world to include reflector mesh assets
        self._add_assets()

        # Actuator (for wing deployment)
        self._add_actuators()

        # Store initial joint positions
        self._store_initial_joint_positions()

        # Close tag
        self._close_mujoco()

        return '\n'.join(self.xml_parts)

    def _add_actuators(self):
        """Add actuators for solar wing control."""
        # Only add actuators if there are solar wings
        if not self.satellite_config:
            return

        self.xml_parts.append('  <actuator>')

        # Deployment actuators using motor type
        # Increase gear ratio for stronger deployment force
        for i, wing in enumerate(self.satellite_config):
            wing_name = f"solar_wing_{wing.axis}_{i}"

            # Deployment joint actuator - needs strong initial force
            actuator_name = f"{wing_name}_deployment_act"
            joint_name = f"{wing_name}_deployment"
            deployment_force = wing.hinge_stiffness * 2.0  # Double force for deployment
            self.xml_parts.append(f'    <motor name="{actuator_name}" gear="{deployment_force}" ctrllimited="true" ctrlrange="-{deployment_force} {deployment_force}" joint="{joint_name}" />')

            # Add actuators for inter-panel hinges (for rigid wings)
            # These need to overcome the accordion fold "locking"
            if not wing.is_flexible:
                for panel_idx in range(1, wing.num_panels):
                    hinge_name = f"{wing_name}_hinge{panel_idx-1}_{panel_idx}"
                    actuator_name = f"{wing_name}_hinge{panel_idx-1}_{panel_idx}_act"
                    # Hinge actuators need even more force to unfold 180° folds
                    hinge_force = wing.hinge_stiffness * 3.0  # Triple force for hinges
                    self.xml_parts.append(f'    <motor name="{actuator_name}" gear="{hinge_force}" ctrllimited="true" ctrlrange="-{hinge_force} {hinge_force}" joint="{hinge_name}" />')

        self.xml_parts.append('  </actuator>')

    def _store_initial_joint_positions(self):
        """Store initial joint positions for folded state."""
        initial_qpos = {}

        # Set initial joint positions for folded state
        for i, wing in enumerate(self.satellite_config):
            wing_name = f"solar_wing_{wing.axis}_{i}"

            # Deployment joint starts at folded position (0 = against body)
            initial_qpos[f"{wing_name}_deployment"] = 0.0

            # Inter-panel hinges: 180-degree fold for true accordion stacking
            if not wing.is_flexible:
                for panel_idx in range(1, wing.num_panels):
                    hinge_name = f"{wing_name}_hinge{panel_idx-1}_{panel_idx}"
                    # True accordion folding with alternating directions:
                    # Even hinges (hinge0_1, hinge2_3): range [0, π] → fold to +π
                    # Odd hinges (hinge1_2): range [-π, 0] → fold to -π
                    if (panel_idx - 1) % 2 == 0:
                        # Even hinge: positive direction
                        initial_qpos[hinge_name] = np.pi  # +180°
                    else:
                        # Odd hinge: negative direction
                        initial_qpos[hinge_name] = -np.pi  # -180°

        # Set initial joint positions for manipulator (folded state)
        if self.manipulator_config is not None:
            folded_angles = self.manipulator_config.get_folded_joint_angles()
            for i, angle in enumerate(folded_angles):
                initial_qpos[f"arm_joint_{i}"] = angle

        # Set initial joint positions for AstroMesh (stowed state)
        if self.include_astromesh and hasattr(self, 'astromesh_config'):
            # AstroMesh ribs start in stowed state (all hinges at max angle)
            for rib_idx in range(self.astromesh_config.ribs_count):
                # Use max angle from joint range for stowed state
                hinge1_max = self.astromesh_config.hinge1_range[1]
                hinge2_max = self.astromesh_config.hinge2_range[1]
                hinge3_max = self.astromesh_config.hinge3_range[1]

                initial_qpos[f"rib_{rib_idx}_hinge1"] = hinge1_max
                initial_qpos[f"rib_{rib_idx}_hinge2"] = hinge2_max
                initial_qpos[f"rib_{rib_idx}_hinge3"] = hinge3_max

        # Store for later use in setting initial positions
        self.initial_joint_positions = initial_qpos

    def build(self):
        """
        Build and compile the MuJoCo model with proper qpos0 for AstroMesh.

        This method overrides the parent build() to set AstroMesh joint qpos0
        to the maximum angle (stowed state), which ensures the ref value in the
        saved XML matches the umbrella_builder behavior.

        Returns:
            Compiled MuJoCo MjModel instance
        """
        # Build XML and compile model using parent method
        model = super().build()

        # Set AstroMesh joints qpos0 to max angle (stowed state)
        # This ensures that when MuJoCo saves the XML, it will set ref=j_max
        # instead of the default ref value, matching umbrella_builder behavior
        if self.include_astromesh:
            for rib_idx in range(self.astromesh_config.ribs_count):
                for hinge_num in [1, 2, 3]:
                    joint_name = f"rib_{rib_idx}_hinge{hinge_num}"
                    joint_idx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
                    if joint_idx >= 0:
                        qpos_idx = model.jnt_qposadr[joint_idx]
                        model.qpos0[qpos_idx] = model.jnt_range[joint_idx, 1]

        return model

    def _add_solar_wing(self, wing_config: SolarWingConfig, index: int):
        """
        Add a single solar wing to the model.

        Args:
            wing_config: Solar wing configuration
            index: Wing index for naming
        """
        wing_name = f"solar_wing_{wing_config.axis}_{index}"

        self.xml_parts.append(f'      <!-- Solar Wing ({wing_config.axis}) -->')

        # Deployment hinge at the 40cm long edge (Z-axis)
        # Wing body is positioned at the body surface
        # For folded state (accordion), panels should lie parallel to body surface (along X-Y plane)
        # The mount position is adjusted so that when folded, panels wrap around the 40cm body edge
        # Position offset to align panel edge with body edge when folded
        mount_pos_x = wing_config.position[0]
        mount_pos_y = wing_config.position[1]
        mount_pos_z = wing_config.position[2]
        self.xml_parts.append(f'      <body name="{wing_name}" pos="{mount_pos_x} {mount_pos_y} {mount_pos_z}">')

        # Determine direction for panel extension
        wing_direction = -1 if wing_config.axis == "left" else 1

        # Deployment joint - wings rotate around Z axis (along the 40cm body edge)
        # The 40cm edge runs along Z, so hinge axis is (0, 0, 1)
        # Joint position is at the wing body origin (no pos specified = origin)
        # This is where Panel0's near edge will connect
        axis_str = "0 0 1"
        # Reduced damping for deployment joint to allow faster initial movement
        deployment_damping = wing_config.hinge_damping * 0.3  # Low damping for quick start
        self.xml_parts.append(f'        <joint name="{wing_name}_deployment" type="hinge" axis="{axis_str}" limited="true" range="{wing_config.deployment_angle} {wing_config.max_deployment_angle}" damping="{deployment_damping}" />')

        # Add panel geometry
        if wing_config.is_flexible:
            self._add_flexible_solar_panels(wing_config, wing_name)
        else:
            self._add_rigid_solar_panel(wing_config, wing_name)

        self.xml_parts.append('      </body>')
    
    def _add_flexible_solar_panels(
        self,
        wing_config: SolarWingConfig,
        wing_name: str
    ):
        """
        Add flexible solar wing using multi-body discretization.

        Each panel is divided into segments connected by spring-damper joints.

        Args:
            wing_config: Solar wing configuration
            wing_name: Name of the wing body
        """
        # Determine extension direction
        wing_direction = -1 if wing_config.axis == "left" else 1

        segments_per_panel = 5
        segment_length = wing_config.panel_length / segments_per_panel

        for panel_idx in range(wing_config.num_panels):
            panel_offset = panel_idx * wing_config.panel_length

            for seg_idx in range(segments_per_panel):
                seg_offset = seg_idx * segment_length
                total_offset = panel_offset + seg_offset

                # Position along X direction (outward from body)
                x_pos = wing_direction * (total_offset + segment_length / 2)
                y_pos = 0
                z_pos = 0

                segment_name = f"{wing_name}_panel{panel_idx}_seg{seg_idx}"

                # Mass per segment
                segment_mass = wing_config.panel_length * wing_config.panel_width * 3.0 / segments_per_panel

                # Geometry: size=(half_length, half_width, half_thickness)
                # Panel extends in X (length), Y (width), Z (thickness)
                self.xml_parts.append(f'        <body name="{segment_name}" pos="{x_pos} {y_pos} {z_pos}">')
                self.xml_parts.append(f'          <geom name="{segment_name}_geom" type="box" size="{segment_length/2} {wing_config.panel_width/2} {wing_config.panel_thickness/2}" mass="{segment_mass}" material="solar_mat" />')

                # Flexible joint (spring-damper via actuator)
                if seg_idx > 0 or panel_idx > 0:
                    # Connect to previous segment
                    damping = 100.0   # Nm·s/rad
                    self.xml_parts.append(f'          <joint name="{segment_name}_flex" type="hinge" axis="0 0 1" limited="true" range="-0.1 0.1" damping="{damping}" />')

                self.xml_parts.append('        </body>')
    
    def _add_rigid_solar_panel(
        self,
        wing_config: SolarWingConfig,
        wing_name: str
    ):
        """
        Add rigid solar wing with hinged multi-panel structure.

        Each panel is connected by hinges at the 40cm long edge (along Z axis).
        The 20cm short edge (along X axis) is perpendicular to deployment direction.

        Panels are nested: Panel0 -> Panel1 -> Panel2 -> Panel3 (chain structure)
        Each panel is a child of the previous panel.

        IMPORTANT: For folded state (accordion), panels should wrap around the body's 40cm edge.
        - panel_length = 40cm (long edge, along Z axis - the hinge axis)
        - panel_width = 20cm (short edge, along X axis - perpendicular to body surface)
        - When folded (deployment angle = 0), panels extend in Y direction (along body surface)
        - When deployed (deployment angle = 90°), panels extend perpendicular to body (in X direction)

        Args:
            wing_config: Solar wing configuration
            wing_name: Name of the wing body
        """
        # Total mass distributed across panels
        total_mass = wing_config.get_total_mass()
        panel_mass = total_mass / wing_config.num_panels

        # Panel dimensions:
        #   panel_length = 40cm (along Z axis - hinge axis, this is the LONG edge)
        #   panel_width = 20cm (along X axis - perpendicular to body when deployed)
        #   panel_thickness = 2cm (along Y axis - thin dimension)
        #
        # Satellite body: 10cm(x) × 20cm(y) × 40cm(z)
        # Wings mount on the 40cm edges (along Z) at Y = ±0.10
        #
        # Folded state (accordion): panels wrap around the 40cm body edge
        #   - Deployment angle = 0
        #   - Panels extend in Y direction (parallel to body surface)
        #   - Left wing at Y=-0.10 extends toward negative Y
        #   - Right wing at Y=+0.10 extends toward positive Y
        #
        # Deployed state:
        #   - Deployment angle = 90° (π/2)
        #   - Panels extend perpendicular to body in X direction
        #   - Left wing extends toward negative X
        #   - Right wing extends toward positive X

        # Wing direction for deployment: left extends in -Y when folded, -X when deployed
        # This is handled by the deployment joint rotation around Z axis
        # We need to set initial positions correctly for folded state

        # Build nested structure: Panel0 is child of wing, Panel1 is child of Panel0, etc.
        for panel_idx in range(wing_config.num_panels):
            panel_name = f"{wing_name}_panel{panel_idx}"

            # For folded state, panels extend in Y direction (parallel to body surface)
            # This makes them wrap around the 40cm body edge compactly
            if panel_idx == 0:
                # Panel0: parent is the wing body
                # Panel0's near edge at Y=0 should be at the deployment hinge
                # Panel extends in Y direction: left wing to -Y, right wing to +Y
                # Panel width (20cm) is along X axis, so half-width is 0.1m
                # Panel length (40cm) is along Z axis, so half-length is 0.2m
                # In folded state, panel extends in Y direction
                # Center position at Y = wing_direction * panel_width/2 = ±0.1m
                wing_direction = -1 if wing_config.axis == "left" else 1
                x_pos = 0  # Center on the hinge line
                y_pos = wing_direction * wing_config.panel_width / 2  # ±0.1m
                z_pos = 0
            else:
                # Panel1-3: parent is the previous panel
                # Parent's far edge is at Y = wing_direction * panel_width from parent's center
                # This panel's near edge should connect to parent's far edge
                wing_direction = -1 if wing_config.axis == "left" else 1
                x_pos = 0
                y_pos = wing_direction * wing_config.panel_width  # ±0.2m
                z_pos = 0

            # Determine indentation based on nesting depth
            indent = '        ' + '  ' * panel_idx
            self.xml_parts.append(f'{indent}<body name="{panel_name}" pos="{x_pos} {y_pos} {z_pos}">')

            # Add hinge joint (except for Panel0 which uses deployment joint from parent)
            if panel_idx > 0:
                hinge_name = f"{wing_name}_hinge{panel_idx-1}_{panel_idx}"
                # Hinge is along the panel length (Z axis, 40cm edge)
                # Hinge position: at the NEAR edge of THIS panel (in Y direction for folded state)
                wing_direction = -1 if wing_config.axis == "left" else 1
                hinge_y_pos = -wing_direction * wing_config.panel_width / 2  # Near edge at ∓0.1m

                # Alternating hinge directions for "accordion" folding pattern
                # Support 180-degree rotation for true compact stacking
                fold_range = np.pi  # 180 degrees for full folding
                if (panel_idx - 1) % 2 == 0:
                    # Even hinge: [0, π] - positive rotation up to 180°
                    range_str = f"0 {fold_range}"
                else:
                    # Odd hinge: [-π, 0] - negative rotation down to -180°
                    range_str = f"-{fold_range} 0"

                # Reduced damping for faster deployment (hinges have less damping than deployment)
                hinge_damping = wing_config.hinge_damping * 0.5  # Half the damping for hinges
                self.xml_parts.append(
                    f'{indent}  <joint name="{hinge_name}" type="hinge" pos="0 {hinge_y_pos} 0" axis="0 0 1" '
                    f'limited="true" range="{range_str}" '
                    f'damping="{hinge_damping}" />'
                )

            # Panel geometry: size=(thickness/2, width/2, length/2)
            # X: 2cm (thickness - thin dimension)
            # Y: 20cm (width - along deployment direction when folded)
            # Z: 40cm (length - along hinge axis)
            # Use purple for right wing, blue for left wing
            if wing_config.axis == "right":
                # Purple color
                rgba = "0.5 0.0 1.0 1"
            else:
                # Blue color
                rgba = "0.0 0.8 1.0 1"

            self.xml_parts.append(
                f'{indent}  <geom name="{panel_name}_geom" type="box" '
                f'size="{wing_config.panel_thickness/2} {wing_config.panel_width/2} {wing_config.panel_length/2}" '
                f'mass="{panel_mass}" material="solar_mat" rgba="{rgba}" />'
            )

            # Add local coordinate axes for debugging (using geom elements for visibility)
            # NOTE: Solar panel axes disabled - uncomment if needed for debugging
            # # X axis (red) - extends along local X
            # self.xml_parts.append(f'{indent}  <geom name="{panel_name}_axis_x" type="box" size="0.1 0.008 0.008" pos="0.05 0 0" rgba="1 0 0 1" contype="0" conaffinity="0"/>')
            # # Y axis (green) - extends along local Y
            # self.xml_parts.append(f'{indent}  <geom name="{panel_name}_axis_y" type="box" size="0.008 0.1 0.008" pos="0 0.05 0" rgba="0 1 0 1" contype="0" conaffinity="0"/>')
            # # Z axis (blue) - extends along local Z
            # self.xml_parts.append(f'{indent}  <geom name="{panel_name}_axis_z" type="box" size="0.008 0.008 0.1" pos="0 0 0.05" rgba="0 0 1 1" contype="0" conaffinity="0"/>')

        # Close all panel bodies in reverse order
        for panel_idx in range(wing_config.num_panels - 1, -1, -1):
            indent = '        ' + '  ' * panel_idx
            self.xml_parts.append(f'{indent}</body>')
    
    def _add_assets(self):
        """Add materials and textures for solar arrays."""
        self.xml_parts.append('  <asset>')
        self.xml_parts.append('    <material name="body_mat" rgba="1.0 0.84 0.0 1"/>')  # 金黄色
        self.xml_parts.append('    <material name="link_mat" rgba="0.6 0.6 0.6 1"/>')
        self.xml_parts.append('    <material name="joint_mat" rgba="0.8 0.3 0.3 1"/>')
        # Solar cell texture
        self.xml_parts.append('    <texture name="solar_cell" type="2d" builtin="checker" width="64" height="64" rgb1="0.2 0.2 0.2" rgb2="0.1 0.1 0.1" />')
        self.xml_parts.append('    <material name="solar_mat" texture="solar_cell" texrepeat="20 8" rgba="0.0 0.8 1.0 1" />')  # 亮蓝色 (left wing)
        self.xml_parts.append('    <material name="solar_mat_purple" texture="solar_cell" texrepeat="20 8" rgba="0.5 0.0 1.0 1" />')  # 紫色 (right wing)
        # AstroMesh materials
        self.xml_parts.append('    <material name="hub_material" rgba="0.8 0.7 0.6 1"/>')  # Hub (light brown)
        self.xml_parts.append('    <material name="truss_material" rgba="0.9 0.9 0.9 1"/>')  # Truss ribs (light gray)

        # Add reflector mesh assets (if any were collected during _add_astromesh_system)
        if hasattr(self, '_reflector_mesh_assets') and self._reflector_mesh_assets:
            for mesh_xml in self._reflector_mesh_assets:
                self.xml_parts.append(mesh_xml)

        self.xml_parts.append('  </asset>')

    def _add_defaults(self):
        """Add default settings for solar arrays."""
        super()._add_defaults()

        # No additional defaults needed for now

    def _add_visual(self):
        """Add visual settings for better rendering."""
        self.xml_parts.append('  <visual>')
        self.xml_parts.append('    <scale framelength="0.2"/>')
        self.xml_parts.append('    <global offwidth="1920" offheight="1080"/>')
        self.xml_parts.append('  </visual>')

    def add_solar_power_sensor(
        self,
        wing_name: str,
        wing_config: SolarWingConfig
    ):
        """
        Add sensor to measure solar power generation.
        
        Args:
            wing_name: Name of the wing
            wing_config: Solar wing configuration
        """
        # This is simulated in Python, not in MuJoCo
        # MuJoCo provides the pose, we compute power externally
        pass
    
    def get_deployment_joint_name(self, wing_axis: str) -> str:
        """Get the name of the deployment joint for a wing."""
        return f"solar_wing_{wing_axis}_0_deployment"

    def _add_manipulator_chain(self, link_idx: int, depth: int = 0):
        """
        Add manipulator links as a chain structure.

        Each link is a child of the previous link, creating a connected arm.

        Satellite body: 10cm (X) × 20cm (Y) × 40cm (Z)
        Arm base installed at vertex (+X, +Y, -Z) = (0.05, 0.10, -0.20)
        When folded (all joints at π), arm segments extend along -Y direction,
        parallel to the 40cm Z-edge and hugging the 40cm×10cm face.

        Args:
            link_idx: Index of the current link to add
            depth: Nesting depth for proper XML indentation
        """
        lp = self.model_params
        if link_idx >= len(lp.joint_params):
            return

        joint = lp.joint_params[link_idx]
        link = lp.link_params[link_idx] if link_idx < len(lp.link_params) else None

        # Only add geometry for manipulator (revolute) joints
        if joint.joint_type == 'R' and link is not None:
            # Get manipulator link info
            if self.manipulator_config is not None and link_idx < self.manipulator_config.num_joints:
                link_length = self.manipulator_config.link_lengths[link_idx] if link_idx < len(self.manipulator_config.link_lengths) else 0.5
                link_mass = self.manipulator_config.link_masses[link_idx] if link_idx < len(self.manipulator_config.link_masses) else 2.0
                joint_axis = self.manipulator_config.joint_axes[link_idx] if link_idx < len(self.manipulator_config.joint_axes) else np.array([0, 1, 0])

                # Indentation increases with depth (each link is nested inside the previous one)
                # Base level is 6 spaces (      ), each level adds 2 spaces
                base_indent = '      '  # 6 spaces (inside base body)
                extra_indent = '  ' * depth  # 2 spaces per nesting level
                indent = base_indent + extra_indent

                # Body position:
                # Satellite body: 10cm(X) × 20cm(Y) × 40cm(Z)
                # Arm base vertex: (-X, +Y, +Z) = (-0.05, 0.10, +0.20) for initial position
                # Arm base will translate to (-X, +Y, +Z) = (-0.05, 0.15, +0.20) during phase 2
                # First link (depth=0): mount at vertex
                # Subsequent links: positioned at the end of previous link
                if depth == 0:
                    # First link mounts on base body vertex at (-X, +Y, +Z) - initial position
                    x_pos = -0.05  # -X face of base body (10cm/2)
                    y_pos = 0.10  # +Y offset (initial position)
                    z_pos = 0.20  # +Z face of base body (40cm/2)
                else:
                    # Subsequent links are positioned at the end of the parent link
                    # Get previous link length
                    prev_length = self.manipulator_config.link_lengths[link_idx - 1] if link_idx > 0 else 0.5
                    # When folded (joint at π), link extends in -Z direction (parallel to 40cm edge)
                    # Since geom is centered at origin (joint in middle), we need to position
                    # the next joint at the far end of the parent link:
                    # Parent link extends from -prev_length/2 to +prev_length/2
                    # When rotated by π, it extends from +prev_length/2 to -prev_length/2
                    # Next joint should be at -prev_length (end of rotated link)
                    x_pos = 0.0
                    y_pos = 0.0
                    z_pos = prev_length  # Joint at end of parent link (at +prev_length before rotation)

                self.xml_parts.append(f'{indent}<body name="arm_link_{link_idx}" pos="{x_pos} {y_pos} {z_pos}">')

                # Add hinge joint
                # Use Y-axis rotation so that when angle=π, link extends in -Z direction (parallel to 40cm Z-edge)
                # When angle=π/2, link extends in +X direction (away from body)
                # When angle=0, link extends in +Z direction (up along the edge)
                joint_axis_rot = np.array([0, 1, 0])  # Y-axis rotation
                self.xml_parts.append(
                    f'{indent}  <joint name="arm_joint_{link_idx}" type="hinge" '
                    f'axis="{joint_axis_rot[0]} {joint_axis_rot[1]} {joint_axis_rot[2]}" '
                    f'limited="true" range="{joint.limits[0]} {joint.limits[1]}"/>'
                )

                # Add link geometry (box for arm segments)
                # Joint axis is Y (0,1,0), so rotation is around Y axis
                # Satellite body: 10cm(X) × 20cm(Y) × 40cm(Z)
                # Arm base at vertex (+X, +Y, -Z) = (0.05, 0.10, -0.20)
                #
                # With Y-axis rotation:
                # - Angle 0: link extends along +Z direction (upward along 40cm edge)
                # - Angle π/2: link extends along +X direction (away from body, extended)
                # - Angle π: link extends along -Z direction (downward along 40cm edge, folded)
                # - Angle -π/2: link extends along -X direction (into body)
                #
                # For folding:
                # - Folded state (angle=π): link extends in -Z direction, hugging the 40cm×10cm face
                # - Extended state (angle=π/2): link extends in +X direction, away from body
                #
                # Box geometry extends along Z axis in its local frame
                # When rotated by joint angle, it points in the appropriate direction
                radius = 0.01  # 1cm radius = 1cm x 1cm cross-section = 1 sq cm

                # Use orange color for manipulator to distinguish from other parts
                rgba = "1.0 0.5 0.0 1"  # Orange

                # Box geometry: extend along Z axis (long axis of the link)
                # IMPORTANT: Joint should connect at START of each link (origin)
                # In MuJoCo, box geom is centered at position
                # To have geom start at origin and extend in +Z direction:
                # - Size: (X, Y, Z) = (radius, radius, link_length/2)
                # - Pos: (0, 0, link_length/2) shifts center to +Z, so geom extends from 0 to link_length
                # This way joint at origin is at geom's START, not middle
                self.xml_parts.append(
                    f'{indent}  <geom name="arm_link_{link_idx}_geom" type="box" '
                    f'size="{radius} {radius} {link_length/2.0}" '
                    f'pos="0 0 {link_length/2.0}" '
                    f'mass="{link_mass}" material="link_mat" rgba="{rgba}"/>'
                )


                # Recursively add next link as child of this link
                # This creates the chain structure
                next_link_idx = link_idx + 1
                if next_link_idx < self.model_params.num_links:
                    self._add_manipulator_chain(next_link_idx, depth + 1)
                else:
                    # This is the last link (end effector), add anchor ball at the end
                    # Anchor ball is positioned at the end of the link (at link_length)
                    # Use same material as AstroMesh hub for consistency
                    anchor_radius = 0.02  # 2cm radius
                    self.xml_parts.append(
                        f'{indent}  <geom name="arm_link_{link_idx}_anchor" type="sphere" '
                        f'pos="0 0 {link_length}" '
                        f'size="{anchor_radius}" '
                        f'material="hub_material" mass="0.05"/>'
                    )

                    # Add local coordinate axes for anchor ball
                    # Anchor ball is at (0, 0, link_length), axes extend from this point
                    # X axis (red) - extends in +X direction
                    self.xml_parts.append(f'{indent}  <geom name="arm_link_{link_idx}_anchor_axis_x" type="box" size="0.08 0.005 0.005" pos="0.04 0 {link_length}" rgba="1 0 0 1" contype="0" conaffinity="0"/>')
                    # Y axis (green) - extends in +Y direction
                    self.xml_parts.append(f'{indent}  <geom name="arm_link_{link_idx}_anchor_axis_y" type="box" size="0.005 0.08 0.005" pos="0 0.04 {link_length}" rgba="0 1 0 1" contype="0" conaffinity="0"/>')
                    # Z axis (blue) - extends in +Z direction
                    self.xml_parts.append(f'{indent}  <geom name="arm_link_{link_idx}_anchor_axis_z" type="box" size="0.005 0.005 0.08" pos="0 0 {link_length + 0.04}" rgba="0 0 1 1" contype="0" conaffinity="0"/>')

                # Close the body (this happens after children are added)
                self.xml_parts.append(f'{indent}</body>')

    def _add_astromesh_system(self):
        """Add AstroMesh umbrella system as separate body in world."""
        # Import umbrella builder configuration
        from ..models.astromesh_config import AstroMeshConfig, UmbrellaRibConfig
        from ..models.umbrella_rib import UmbrellaRib
        from ..utils.reflector_mesh import generate_mujoco_geom
        from ..utils.reflector_mesh import (
            create_reflector_mesh_from_anchors,
            generate_mujoco_mesh_asset
        )

        # Create AstroMesh configuration - use AstroMeshConfig default values
        # Only specify link lengths in UmbrellaRibConfig
        # Other parameters (link_radius, hub_radius) will use AstroMeshConfig defaults
        rib_config = UmbrellaRibConfig(
            link1_length=0.30,      # 30 cm - Link geometry only
            link2_length=0.30,      # 30 cm
            link3_length=0.30,      # 30 cm
            # link_radius uses AstroMeshConfig default (0.0025m = 0.25cm)
            # link_mass uses AstroMeshConfig default (0.1kg)
            # Note: hinge ranges are controlled by AstroMeshConfig.hinge*_range
        )

        self.astromesh_config = AstroMeshConfig(
            # Reflector dimensions
            reflector_major_axis=1.2,      # Long axis [m]
            reflector_minor_axis=0.6,      # Short axis [m]

            # Umbrella ribs
            ribs_count=6,
            rib_config=rib_config,

            # Hub - use default from AstroMeshConfig (0.02m = 2cm)
            # hub_radius=0.02 (default), hub_mass=0.2 (default)

            # Deployment timing
            deployment_duration=13.0,      # [s]
        )

        offset_z = self.astromesh_offset
        config = self.astromesh_config
        rib_config = config.rib_config

        # Add comment and create AstroMesh body
        self.xml_parts.append(f'    <!-- AstroMesh Umbrella System (initial at Z-0.2m) -->')
        self.xml_parts.append(f'    <body name="astromesh_hub" pos="0 0 -0.2">')

        # Add freejoint for independent movement
        self.xml_parts.append(f'      <freejoint/>')

        # Hub geometry
        self.xml_parts.append(f'      <geom name="astromesh_hub_geom" type="cylinder" '
                             f'size="{config.hub_radius:.4f} {config.hub_radius:.4f}" '
                             f'mass="{config.hub_mass:.4f}" '
                             f'material="hub_material" rgba="0.8 0.7 0.6 1"/>')

        # Add 6 umbrella ribs
        for i in range(config.ribs_count):
            self._add_umbrella_rib(i, config, rib_config)

        # Add reflector mesh (visual-only, attached to astromesh_hub body)
        # The reflector will be initially invisible (alpha=0) and shown in Phase 7
        self._add_reflector_mesh_to_astromesh_hub(config, rib_config)

        self.xml_parts.append(f'    </body>')

    def _add_reflector_mesh_to_astromesh_hub(self, config: AstroMeshConfig,
                                             rib_config: UmbrellaRibConfig):
        """Add reflector mesh asset and geom to AstroMesh hub body.

        The reflector is positioned at the hub's -Z axis and will be
        visible-only (contype=0, conaffinity=0). Initially transparent
        (alpha=0) and will be shown during Phase 7.

        Args:
            config: AstroMeshConfig instance
            rib_config: UmbrellaRibConfig instance
        """
        # Import for mesh generation
        from ..utils.reflector_mesh import ReflectorMeshGenerator

        # Use reflector parameters from configuration directly
        # Generate parabolic surface using config parameters
        # Parabolic: z = curvature * (r / radius)^2 + adjusted_center_z
        reflector_radius = config.reflector_radius
        curvature = config.reflector_curvature
        adjusted_center_z = config.reflector_adjusted_center_z

        # Generate mesh using parabolic formula directly (no fitting needed)
        # Create vertices manually using the parabolic equation
        radial_segments = config.reflector_radial_segments
        angular_segments = config.reflector_angular_segments

        # Generate polar grid
        radii = np.linspace(0, reflector_radius, radial_segments)
        angles = np.linspace(0, 2 * np.pi, angular_segments, endpoint=False)

        # Generate vertices
        vertices = []
        for r in radii:
            for theta in angles:
                x = r * np.cos(theta)
                y = r * np.sin(theta)
                # Parabolic: z = curvature * (r / radius)^2 + adjusted_center_z
                z = curvature * (r / reflector_radius)**2 + adjusted_center_z
                vertices.append([x, y, z])

        vertices = np.array(vertices)

        # Generate faces (triangular mesh)
        # Create double-sided triangles to ensure visibility from both sides
        faces = []
        for i in range(radial_segments - 1):
            for j in range(angular_segments):
                # Current ring vertices
                v0 = i * angular_segments + j
                v1 = v0 + 1 if j < angular_segments - 1 else i * angular_segments
                # Next ring vertices
                v2 = (i + 1) * angular_segments + j
                v3 = v2 + 1 if j < angular_segments - 1 else (i + 1) * angular_segments
                # Two triangles per quad (front-facing)
                faces.append([v0, v2, v1])
                faces.append([v1, v2, v3])
                # Two triangles per quad (back-facing - reversed winding order)
                faces.append([v0, v1, v2])
                faces.append([v1, v3, v2])

        faces = np.array(faces, dtype=np.int32)

        # Generate mesh asset XML (only the mesh part, without <asset> tags)
        # Flatten vertices
        v_flat = vertices.flatten()
        v_str = ' '.join(f'{v:.6f}' for v in v_flat)

        # Flatten faces (convert to 0-based)
        f_flat = faces.flatten()
        f_str = ' '.join(f'{int(f)}' for f in f_flat)

        # Store only the mesh tag for adding to <asset> section later
        mesh_xml = f'        <mesh name="reflector_mesh"\n' \
                   f'              vertex="{v_str}"\n' \
                   f'              face="{f_str}"/>'

        if not hasattr(self, '_reflector_mesh_assets'):
            self._reflector_mesh_assets = []
        self._reflector_mesh_assets.append(mesh_xml)

        # Add reflector geom (visual-only, initially fully transparent)
        # The geom is attached to the astromesh_hub body, so it will follow hub movement
        # The reflector is positioned at hub's -Z axis
        # Initially fully transparent (alpha=0.0), will become semi-transparent in Phase 7
        geom_xml = f'      <geom name="reflector_geom"\n' \
                   f'            type="mesh"\n' \
                   f'            mesh="reflector_mesh"\n' \
                   f'            contype="0"\n' \
                   f'            conaffinity="0"\n' \
                   f'            rgba="1.0 0.84 0.0 0.0"/>'

        self.xml_parts.append(geom_xml)
    
    def _add_umbrella_rib(self, rib_idx: int, config: AstroMeshConfig,
                          rib_config: UmbrellaRibConfig):
        """Add a single umbrella rib with 3 hinge-connected links.

        Creates a proper hierarchical structure: Hub -> Hinge1 -> Link1 -> Hinge2 -> Link2 -> Hinge3 -> Link3 -> Anchor

        Each rib extends from the hub and consists of 3 hinge-connected links.
        Ribs are positioned at different angles around the hub (e.g., 0°, 60°, 120°, ...).
        Each body's local X axis points in the radial direction (using quaternion rotation).

        Args:
            rib_idx: Rib index (0 to n-1)
            config: AstroMeshConfig instance
            rib_config: UmbrellaRibConfig instance
        """
        rib_name = f"rib_{rib_idx}"

        # Calculate radial angle for this rib (60° intervals for 6 ribs)
        angle_offset = 2 * np.pi * rib_idx / config.ribs_count

        # Position at hub edge in world coordinates
        start_pos_x = config.hub_radius * np.cos(angle_offset)
        start_pos_y = config.hub_radius * np.sin(angle_offset)

        # All hinges use -Y axis for downward folding (except hinge2 which uses +Y)
        # Use hinge ranges from AstroMeshConfig (same as demo 30)
        hinge1_min, hinge1_max = config.hinge1_range  # (1.3, 3.0)
        hinge2_min, hinge2_max = config.hinge2_range  # (3.6, 6.5)
        hinge3_min, hinge3_max = config.hinge3_range  # (3.2, 6.5)
        hinge_ref = config.hinge_ref  # 1.5 rad

        # Quaternion for Link1:
        # 1. Rotation around Z axis to point radially outward in XY plane
        # 2. Additional rotation around Y axis to make X axis point upward (aligned with hub +Z)
        #
        # Initial orientation before hinge rotation:
        # - Link1 X axis: points upward (aligned with hub +Z)
        # - Link1 Y axis: tangential direction (in XY plane)
        # - Link1 Z axis: radial inward (opposite to rib direction)

        # First rotation: around Z axis to orient radially
        half_angle = angle_offset / 2
        qz_w = np.cos(half_angle)
        qz_x = 0.0
        qz_y = 0.0
        qz_z = np.sin(half_angle)

        # Second rotation: around Y axis by -90 degrees (-π/2)
        # This rotates X axis from horizontal to vertical (upward, +Z direction)
        half_pi_2 = (-np.pi / 2) / 2
        qy_w = np.cos(half_pi_2)
        qy_x = 0.0
        qy_y = np.sin(half_pi_2)
        qy_z = 0.0

        # Combine quaternions: q = qz * qy
        # Quaternion multiplication: (w1,x1,y1,z1) * (w2,x2,y2,z2)
        quat_w = qz_w * qy_w - qz_x * qy_x - qz_y * qy_y - qz_z * qy_z
        quat_x = qz_w * qy_x + qz_x * qy_w + qz_y * qy_z - qz_z * qy_y
        quat_y = qz_w * qy_y - qz_x * qy_z + qz_y * qy_w + qz_z * qy_x
        quat_z = qz_w * qy_z + qz_x * qy_y - qz_y * qy_x + qz_z * qy_w

        # === Link1 (proximal, connected to hub via hinge1) ===
        # Link1 body is positioned at hub edge, oriented radially outward
        self.xml_parts.append(f'      <body name="{rib_name}_link1" '
                             f'pos="{start_pos_x:.6f} {start_pos_y:.6f} 0.0" '
                             f'quat="{quat_w:.6f} {quat_x:.6f} {quat_y:.6f} {quat_z:.6f}">')

        # === Hinge1: Joint connecting Hub to Link1 ===
        # This joint is defined INSIDE Link1 body (MuJoCo standard syntax)
        # It represents the rotational constraint between Hub (parent) and Link1 (child)
        # Axis is -Y in Link1's local frame (tangential direction)
        self.xml_parts.append(f'        <!-- Hinge1: Hub -> Link1 connection (defined in Link1 body per MuJoCo syntax) -->')
        self.xml_parts.append(f'        <joint name="{rib_name}_hinge1" type="hinge" axis="0 -1 0" '
                             f'range="{hinge1_min:.4f} {hinge1_max:.4f}" '
                             f'ref="{hinge_ref:.4f}" '
                             f'stiffness="10.0" damping="1.0"/>')

        # Link1 geom: box along X axis (radial direction in body frame)
        l1_half = rib_config.link1_length / 2
        l1_radius = rib_config.link_radius
        # Position in body's local frame: centered along X axis
        self.xml_parts.append(f'        <geom name="{rib_name}_link1_geom" type="box" '
                             f'pos="{l1_half:.4f} 0 0" '
                             f'size="{l1_half:.4f} {l1_radius:.4f} {l1_radius:.4f}" '
                             f'material="truss_material" mass="{rib_config.link_mass:.4f}"/>')

        # === Link2 (middle, connected to Link1 via hinge2) ===
        # Position at end of link1 in body's local frame
        # Add quaternion: 180 degree rotation around Y axis to flip X axis
        # This makes Link2's X axis point downward (opposite to Hub +Z) in stowed state
        qy_pi_w = np.cos(np.pi / 2)  # cos(π/2) = 0
        qy_pi_x = 0.0
        qy_pi_y = np.sin(np.pi / 2)  # sin(π/2) = 1
        qy_pi_z = 0.0
        self.xml_parts.append(f'        <body name="{rib_name}_link2" '
                             f'pos="{rib_config.link1_length:.4f} 0 0" '
                             f'quat="{qy_pi_w:.6f} {qy_pi_x:.6f} {qy_pi_y:.6f} {qy_pi_z:.6f}">')

        # === Hinge2: Joint connecting Link1 to Link2 ===
        # This joint is defined INSIDE Link2 body (MuJoCo standard syntax)
        # It represents: rotational constraint between Link1 (parent) and Link2 (child)
        # Axis is +Y in Link2's local frame - positive rotation direction (opposite to hinge1 and hinge3)
        self.xml_parts.append(f'          <!-- Hinge2: Link1 -> Link2 connection (defined in Link2 body per MuJoCo syntax) -->')
        self.xml_parts.append(f'          <joint name="{rib_name}_hinge2" type="hinge" axis="0 1 0" '
                             f'range="{hinge2_min:.4f} {hinge2_max:.4f}" '
                             f'ref="{hinge_ref:.4f}" '
                             f'stiffness="10.0" damping="1.0"/>')

        # Link2 geom
        l2_half = rib_config.link2_length / 2
        self.xml_parts.append(f'          <geom name="{rib_name}_link2_geom" type="box" '
                             f'pos="{l2_half:.4f} 0 0" '
                             f'size="{l2_half:.4f} {l1_radius:.4f} {l1_radius:.4f}" '
                             f'material="truss_material" mass="{rib_config.link_mass:.4f}"/>')

        # === Link3 (distal, connected to Link2 via Hinge3) ===
        # Add quaternion: 180 degree rotation around Y axis to flip X axis upward
        # This makes Link3's X axis point upward (aligned with Hub +Z) in stowed state
        qy_pi_w = np.cos(np.pi / 2)  # cos(π/2) = 0
        qy_pi_x = 0.0
        qy_pi_y = np.sin(np.pi / 2)  # sin(π/2) = 1
        qy_pi_z = 0.0
        self.xml_parts.append(f'          <body name="{rib_name}_link3" '
                             f'pos="{rib_config.link2_length:.4f} 0 0" '
                             f'quat="{qy_pi_w:.6f} {qy_pi_x:.6f} {qy_pi_y:.6f} {qy_pi_z:.6f}">')

        # === Hinge3: Joint connecting Link2 to Link3 ===
        # This joint is defined INSIDE Link3 body (MuJoCo standard syntax)
        # It represents the rotational constraint between Link2 (parent) and Link3 (child)
        # Axis is -Y in Link3's local frame - negative rotation direction (same as hinge1)
        self.xml_parts.append(f'            <!-- Hinge3: Link2 -> Link3 connection (defined in Link3 body per MuJoCo syntax) -->')
        self.xml_parts.append(f'            <joint name="{rib_name}_hinge3" type="hinge" axis="0 -1 0" '
                             f'range="{hinge3_min:.4f} {hinge3_max:.4f}" '
                             f'ref="{hinge_ref:.4f}" '
                             f'stiffness="10.0" damping="1.0"/>')

        # Link3 geom
        l3_half = rib_config.link3_length / 2
        self.xml_parts.append(f'            <geom name="{rib_name}_link3_geom" type="box" '
                             f'pos="{l3_half:.4f} 0 0" '
                             f'size="{l3_half:.4f} {l1_radius:.4f} {l1_radius:.4f}" '
                             f'material="truss_material" mass="{rib_config.link_mass:.4f}"/>')

        # Anchor point (sphere geom at the end of Link3)
        # This is a fixed attachment point for the reflector mesh, not a joint
        self.xml_parts.append(f'            <geom name="{rib_name}_anchor" type="sphere" '
                             f'pos="{rib_config.link3_length:.4f} 0 0" '
                             f'size="{0.02:.4f}" '
                             f'material="hub_material" mass="0.01"/>')

        # Close all bodies (proper nesting: link3 inside link2 inside link1)
        self.xml_parts.append(f'          </body>')  # link3
        self.xml_parts.append(f'        </body>')  # link2
        self.xml_parts.append(f'      </body>')  # link1


class OrbitalRobotSimulator:
    """Coupled orbital-attitude-manipulator simulator."""
    
    def __init__(
        self,
        model,
        data,
        orbit_config=None,
        satellite: SolarArraySatellite = None
    ):
        """
        Initialize coupled simulator.

        Args:
            model: MuJoCo MjModel instance
            data: MuJoCo MjData instance
            orbit_config: Optional orbital elements
            satellite: SolarArraySatellite instance
        """
        if not MUJOCO_AVAILABLE:
            raise ImportError(
                "MuJoCo is not installed. Install it with: pip install mujoco"
            )

        from .simulator import MujocoSimulator
        from ..orbital.orbital_dynamics import OrbitalDynamics
        from ..orbital.attitude_dynamics import AttitudeDynamics, AttitudeState

        # Initialize base MuJoCo simulator
        self.base_sim = MujocoSimulator(model, data)

        self.model = model
        self.data = data
        self.orbit_config = orbit_config
        self.satellite = satellite

        # Initialize orbital dynamics
        self.orbital_dynamics = OrbitalDynamics()
        self.attitude_dynamics = AttitudeDynamics()

        # Orbital state [rx, ry, rz, vx, vy, vz] - default LEO orbit
        if orbit_config is not None:
            self.orbital_state = orbit_config.to_state_vector(0)
        else:
            # Default: 500 km circular orbit
            r = OrbitalDynamics.R_EARTH + 500e3
            v = np.sqrt(OrbitalDynamics.MU_EARTH / r)
            self.orbital_state = np.array([r, 0, 0, 0, v, 0])

        # Attitude state
        self.attitude_state = AttitudeState(
            q=np.array([1.0, 0.0, 0.0, 0.0]),  # Identity quaternion
            omega=np.zeros(3)
        )

        # Time
        self.time = 0.0

        # Solar wing states
        self.wing_states = {}
        for wing in [satellite.left_wing, satellite.right_wing]:
            if wing is not None:
                self.wing_states[wing.axis] = {
                    'angle': wing.deployment_angle,
                    'velocity': 0.0,
                    'locked': False,
                    'vibration': np.zeros(5)  # 5 modal coordinates
                }

        # Sun direction (simplified: fixed in ECI)
        self.sun_vector = np.array([1.0, 0.0, 0.0])

        # Base reaction monitoring
        self.base_reaction_history = []
    
    def step_coupled(
        self,
        dt: float,
        arm_control: np.ndarray = None,
        wing_control: np.ndarray = None
    ):
        """
        Step coupled orbital-attitude-manipulator dynamics.

        Args:
            dt: Time step [s]
            arm_control: Arm joint torques
            wing_control: Wing deployment torques
        """
        # 1. Update orbital state (largest time scale)
        self._update_orbital_dynamics(dt)

        # 2. Compute environmental torques
        external_torque = self._compute_environmental_torques()

        # 3. Update attitude dynamics
        self._update_attitude_dynamics(dt, external_torque)

        # 4. Apply wing control
        if wing_control is not None:
            self._apply_wing_control(wing_control)

        # 5. Step MuJoCo (arm + wing mechanics)
        if arm_control is not None:
            self.base_sim.step(arm_control)
        else:
            self.base_sim.step()

        # 6. Update time
        self.time = self.data.time

        # 7. Update wing states from MuJoCo
        self._update_wing_states()

        # 8. Compute and store base reaction
        base_reaction = self._compute_base_reaction()
        self.base_reaction_history.append(base_reaction)
        if len(self.base_reaction_history) > 1000:
            self.base_reaction_history.pop(0)

    def step(
        self,
        dt: float,
        arm_control: np.ndarray = None,
        wing_control: np.ndarray = None
    ):
        """
        Step simulation (alias for step_coupled).

        Args:
            dt: Time step [s]
            arm_control: Arm joint torques
            wing_control: Wing deployment torques
        """
        self.step_coupled(dt, arm_control, wing_control)
    
    def _apply_wing_control(self, torques: np.ndarray):
        """
        Apply deployment torques to solar wings.

        Args:
            torques: Array of deployment torques [Nm]
        """
        # Apply to MuJoCo actuators
        for i, (axis, torque) in enumerate(zip(self.wing_states.keys(), torques)):
            joint_name = f"solar_wing_{axis}_0_deployment"
            joint_idx = self.model.joint_names.index(joint_name)
            self.data.ctrl[joint_idx] = torque

    def _update_wing_states(self):
        """Update solar wing states from MuJoCo."""
        for axis, wing_state in self.wing_states.items():
            joint_name = f"solar_wing_{axis}_0_deployment"
            joint_idx = self.model.joint_names.index(joint_name)

            # Get angle and velocity from MuJoCo
            wing_state['angle'] = self.data.qpos[joint_idx]
            wing_state['velocity'] = self.data.qvel[joint_idx]

    def _update_orbital_dynamics(self, dt: float):
        """
        Update orbital state.

        Args:
            dt: Time step [s]
        """
        r = self.orbital_state[:3]
        v = self.orbital_state[3:]

        # Two-body acceleration
        a = self.orbital_dynamics.two_body_acceleration(r)

        # Simple Euler integration (can upgrade to RK4)
        v_new = v + a * dt
        r_new = r + v * dt

        self.orbital_state = np.concatenate([r_new, v_new])

    def _update_attitude_dynamics(self, dt: float, external_torque: np.ndarray):
        """
        Update attitude state.

        Args:
            dt: Time step [s]
            external_torque: External torque vector [Nm]
        """
        if self.satellite is None:
            return

        # Get inertia tensor
        I_body = self.satellite.body_params.inertia

        # Propagate attitude dynamics
        self.attitude_state = self.attitude_dynamics.propagate(
            self.attitude_state, dt, I_body, external_torque
        )

    def _compute_environmental_torques(self) -> np.ndarray:
        """
        Compute environmental torques acting on the satellite.

        Returns:
            Torque vector [Nm]
        """
        if self.satellite is None:
            return np.zeros(3)

        # Gravity gradient torque
        r_body = self.orbital_state[:3]
        I_body = self.satellite.body_params.inertia
        gg_torque = self.attitude_dynamics.gravity_gradient_torque(r_body, I_body)

        # Solar radiation pressure torque (simplified)
        srp_torque = self._compute_srp_torque()

        return gg_torque + srp_torque

    def _compute_srp_torque(self) -> np.ndarray:
        """
        Compute solar radiation pressure torque.

        Returns:
            Torque vector [Nm]
        """
        if self.satellite is None:
            return np.zeros(3)

        # SRP pressure at Earth orbit
        P0 = 4.56e-6  # N/m^2

        torque = np.zeros(3)

        # Compute SRP torque for each wing
        for wing in [self.satellite.left_wing, self.satellite.right_wing]:
            if wing is not None:
                # Wing area
                area = wing.panel_length * wing.panel_width * wing.num_panels

                # Simplified: force in sun direction
                force_mag = P0 * area * (1 + wing.specular_reflectance - wing.diffuse_reflectance)
                force = force_mag * self.sun_vector

                # Torque = arm x force
                arm = wing.position
                torque += np.cross(arm, force)

        return torque

    def _compute_base_reaction(self) -> np.ndarray:
        """
        Compute base reaction torque from manipulator motion.

        Returns:
            Base torque [Nm]
        """
        # Get arm joint velocities
        if self.satellite is None or self.satellite.manipulator is None:
            return np.zeros(3)

        # Simplified model: base reaction proportional to arm velocity change
        dq = self.data.qvel[6:6+self.satellite.manipulator.num_joints]

        # Reaction torque approximation (Jacobian-based)
        # This is a simplified model; full implementation would compute J^T * M * ddq
        reaction_torque = np.zeros(3)
        reaction_torque[1] = np.sum(dq) * 0.1  # Pitch coupling

        return reaction_torque
    
    def get_power_generation(self) -> float:
        """
        Compute total power generation.
        
        Returns:
            Total power [W]
        """
        if self.satellite is None:
            return 0.0
        
        # Get base orientation from MuJoCo
        q = self.data.qpos[3:7]  # Quaternion
        power = self.satellite.compute_power_generation(
            self.sun_vector,
            q,
            {k: v['angle'] for k, v in self.wing_states.items()}
        )
        
        return power
    
    def get_full_state(self) -> dict:
        """
        Get complete simulation state.

        Returns:
            Dictionary with orbital, attitude, wings, and robot states
        """
        base_state = self.base_sim.get_state()

        # Compute orbital altitude
        r = self.orbital_state[:3]
        altitude = np.linalg.norm(r) - self.orbital_dynamics.R_EARTH

        return {
            'time': self.time,
            'orbital': {
                'position': self.orbital_state[:3],
                'velocity': self.orbital_state[3:],
                'altitude': altitude,
            },
            'attitude': {
                'quaternion': self.attitude_state.q,
                'angular_velocity': self.attitude_state.omega,
            },
            'solar_wings': self.wing_states,
            'power': self.get_power_generation(),
            'robot': base_state,
            'base_reaction': self.base_reaction_history[-1] if self.base_reaction_history else np.zeros(3),
        }

    def get_orbital_elements(self):
        """
        Get current orbital elements.

        Returns:
            OrbitalElements object
        """
        from ..orbital.orbital_elements import OrbitalElements
        return OrbitalElements.from_state_vector(self.orbital_state)

    def reset(self):
        """Reset simulation to initial state."""
        self.time = 0.0
        self.base_sim.reset()

        # Reset wing states
        for wing_state in self.wing_states.values():
            wing_state['angle'] = 0.0
            wing_state['velocity'] = 0.0
            wing_state['locked'] = False
            wing_state['vibration'] = np.zeros(5)

        # Reset base reaction history
        self.base_reaction_history = []


def create_mujoco_model_from_satellite(
    satellite: SolarArraySatellite,
    include_astromesh: bool = False,
    astromesh_offset: float = 5.0,
    verbose: bool = False
):
    """
    Create MuJoCo model from SolarArraySatellite.
    
    Args:
        satellite: SolarArraySatellite instance
        include_astromesh: Whether to include AstroMesh system
        astromesh_offset: Z-axis offset for AstroMesh from satellite body [m]
        verbose: Print build progress
        
    Returns:
        Tuple of (model, data) MuJoCo objects
    """
    if not MUJOCO_AVAILABLE:
        raise ImportError(
            "MuJoCo is not installed. Install it with: pip install mujoco"
        )
    
    if verbose:
        print(f"Creating MuJoCo model for satellite:")
        print(f"  Body mass: {satellite.body_params.mass} kg")
        print(f"  Wings: {len([w for w in [satellite.left_wing, satellite.right_wing] if w is not None])}")
        if satellite.manipulator is not None:
            print(f"  Manipulator DOF: {satellite.manipulator.num_joints}")
        if include_astromesh:
            print(f"  AstroMesh: enabled (offset: {astromesh_offset}m)")
    
    # Convert to ModelParameters
    params = satellite.to_model_parameters()

    # Build MuJoCo model
    builder = SolarArrayMuJoCoBuilder(params, include_astromesh, astromesh_offset)
    model = builder.build()
    data = mujoco.MjData(model)

    # Set initial joint positions for folded state
    # MuJoCo stores joint names in model.names, need to find joint indices
    for joint_name, joint_pos in builder.initial_joint_positions.items():
        # Find joint index by name
        joint_idx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_idx >= 0:
            # Get the qpos address for this joint
            qpos_idx = model.jnt_qposadr[joint_idx]
            data.qpos[qpos_idx] = joint_pos

    # Set base pose to origin with identity orientation
    # Freejoint has 7 DOF: pos (3) + quat (4)
    data.qpos[0:3] = [0.0, 0.0, 0.0]  # Position at origin
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]  # Identity quaternion

    # Forward kinematics to update body positions
    mujoco.mj_forward(model, data)

    return model, data
