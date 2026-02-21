"""MuJoCo model builder for integrated space robot + AstroMesh system."""

import numpy as np
from typing import Optional, TYPE_CHECKING

try:
    import mujoco
    MUJOCO_AVAILABLE = True
except ImportError:
    MUJOCO_AVAILABLE = False
    if TYPE_CHECKING:
        import mujoco

from ..models.integrated_system_config import IntegratedSystemConfig
from ..models.solar_array_satellite import ModelParameters
from ..models.astromesh_config import AstroMeshConfig
from ..utils.reflector_mesh import (
    EllipticalParaboloidFitter,
    ReflectorMeshGenerator,
)
from .builder import MujocoModelBuilder


class IntegratedAstroMeshSystemBuilder:
    """Builder for integrated space robot + AstroMesh system.

    This builder creates a unified MuJoCo model containing:
    1. Floating base (16U CubeSat)
    2. Solar wings (accordion deployment)
    3. Manipulator arm (4 DOF chain)
    4. 2 DOF connector (coarse pointing)
    5. AstroMesh hub
    6. Umbrella ribs (6 ribs, 3 links each)
    7. Reflector mesh (gold semi-transparent)
    8. Rib-end 2 DOF joints (fine pointing, optional)

    Model structure:
        worldbody
          └─ base (floating)
              ├─ x_axis_body, y_axis_body, z_axis_body (visualization)
              ├─ solar_wing_left (deployment + hinges)
              ├─ solar_wing_right (deployment + hinges)
              ├─ arm_link_0 → arm_link_1 → ... → arm_link_N
              │   └─ connector_2dof_Y → connector_2dof_Z
              │       └─ astromesh_hub
              │           ├─ rib_0 (link1 → link2 → link3 → anchor + 2 DOF)
              │           ├─ rib_1 (link1 → link2 → link3 → anchor + 2 DOF)
              │           └─ ... (6 ribs total)
              └─ reflector_mesh (visual-only)
    """

    def __init__(self, config: IntegratedSystemConfig):
        """Initialize builder with integrated system configuration.

        Args:
            config: IntegratedSystemConfig instance
        """
        if not MUJOCO_AVAILABLE:
            raise ImportError(
                "MuJoCo is not installed. Install it with: pip install mujoco"
            )

        self.config = config
        self.xml_parts = []
        self.initial_joint_positions = {}

        # Convert robot_config to ModelParameters if needed
        if hasattr(config.robot_config, 'to_model_parameters'):
            self.robot_params = config.robot_config.to_model_parameters()
        else:
            self.robot_params = config.robot_config

        self.astromesh_config = config.astromesh_config

    def build(self) -> mujoco.MjModel:
        """Build integrated MuJoCo model.

        Returns:
            Compiled MuJoCo MjModel instance
        """
        xml_str = self._build_xml()
        model = mujoco.MjModel.from_xml_string(xml_str)

        # Apply initial joint positions from initial_joint_positions dictionary
        for joint_name, initial_pos in self.initial_joint_positions.items():
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            if joint_id >= 0:
                qpos_addr = model.jnt_qposadr[joint_id]
                model.qpos0[qpos_addr] = initial_pos

        return model

    def _build_xml(self) -> str:
        """Build complete MuJoCo XML string.

        Returns:
            Complete MuJoCo XML as string
        """
        self.xml_parts = []

        # XML header
        self._add_header()

        # Compiler options
        self._add_compiler()

        # Options
        self._add_options()

        # Assets (materials, textures, meshes)
        self._add_assets()

        # Defaults
        self._add_defaults()

        # Visual settings
        self._add_visual()

        # World body (integrated structure)
        self._add_world_body()

        # Actuators
        self._add_actuators()

        # Collision filtering (outside worldbody) - DISABLED FOR NOW
        # self._add_collision_filtering()

        # Close tag
        self._close_mujoco()

        return '\n'.join(self.xml_parts)

    def _add_header(self):
        """Add XML header."""
        self.xml_parts.append('<?xml version="1.0" ?>')
        self.xml_parts.append('<mujoco>')

    def _add_compiler(self):
        """Add compiler settings."""
        self.xml_parts.append('  <compiler angle="radian" coordinate="local" inertiafromgeom="auto"/>')

    def _add_options(self):
        """Add simulation options."""
        # Note: gravity is enabled for fixed-base simulation
        # For zero-gravity space environment, set gravity="disable"
        self.xml_parts.append('  <option>')
        self.xml_parts.append('    <flag gravity="enable" contact="enable"/>')
        self.xml_parts.append('  </option>')

    def _add_defaults(self):
        """Add default settings."""
        self.xml_parts.append('  <default>')
        self.xml_parts.append('    <joint damping="10.0"/>')
        self.xml_parts.append('    <geom friction="0.5 0.5 0.1"/>')
        self.xml_parts.append('  </default>')

    def _add_visual(self):
        """Add visual settings."""
        self.xml_parts.append('  <visual>')
        self.xml_parts.append('    <scale framelength="0.03"/>')  # Thinner axes for debugging
        self.xml_parts.append('    <global offwidth="1920" offheight="1080"/>')
        self.xml_parts.append('  </visual>')

    def _add_world_body(self):
        """Build integrated worldbody structure."""
        self.xml_parts.append('  <worldbody>')

        # Add lighting
        self._add_lighting()

        # Add base body (from robot)
        self._add_base_body()

        # Close base body (temporarily, will reopen for solar wings and arm)
        # Instead, we'll add everything inside base before closing

        # Add coordinate axes
        self._add_coordinate_axes()

        # Add solar wings (from robot)
        self._add_solar_wings()

        # Add manipulator chain (from robot, with integrated AstroMesh at end)
        # Note: Solar wings and manipulator are added inside base body
        # The base body will be closed after adding these components

        # Add manipulator chain (from robot, with integrated AstroMesh at end)
        self._add_manipulator_chain_with_astromesh()

        # Close base body
        self.xml_parts.append('    </body>')

        # Add reflector mesh (visual-only, at worldbody level)
        self._add_reflector_geom()

        # Close worldbody
        self.xml_parts.append('  </worldbody>')

    def _add_lighting(self):
        """Add light sources."""
        self.xml_parts.append('    <light directional="false" diffuse="1.0 1.0 1.0" specular="0.4 0.4 0.4" pos="0 0 5"/>')
        self.xml_parts.append('    <light directional="false" diffuse="0.3 0.3 0.3" specular="0 0 0" pos="-2 2 3"/>')
        self.xml_parts.append('    <light directional="true" diffuse="0.8 0.8 0.8" specular="0.5 0.5 0.5" dir="1 0 -0.5" castshadow="true"/>')

    def _add_base_body(self):
        """Add the base body with 16U CubeSat dimensions (fixed for now)."""
        lp = self.robot_params

        self.xml_parts.append('    <body name="base" pos="0 0 0">')

        # Note: freejoint is disabled to keep base fixed for now
        # TODO: Re-enable when implementing floating base control
        # self.xml_parts.append('      <freejoint name="base_freejoint"/>')

        # Add base geometry - 16U CubeSat: 10cm x 20cm x 40cm
        if lp.base_params.mass > 0:
            half_x = 0.05  # 10cm / 2
            half_y = 0.10  # 20cm / 2
            half_z = 0.20  # 40cm / 2
            self.xml_parts.append(
                f'      <geom name="base_geom" type="box" '
                f'size="{half_x} {half_y} {half_z}" mass="{lp.base_params.mass}" '
                f'material="body_mat"/>'
            )

    def _add_coordinate_axes(self):
        """Add coordinate axes visualization."""
        # X axis (red)
        self.xml_parts.append('      <body name="x_axis_body" pos="0.06 0 0">')
        self.xml_parts.append('        <geom name="base_x_axis" type="box" size="0.08 0.005 0.005" pos="0.04 0 0" rgba="1 0 0 1"/>')
        self.xml_parts.append('      </body>')

        # Y axis (green)
        self.xml_parts.append('      <body name="y_axis_body" pos="0 0.11 0">')
        self.xml_parts.append('        <geom name="base_y_axis" type="box" size="0.005 0.08 0.005" pos="0 0.04 0" rgba="0 1 0 1"/>')
        self.xml_parts.append('      </body>')

        # Z axis (blue)
        self.xml_parts.append('      <body name="z_axis_body" pos="0 0 0.21">')
        self.xml_parts.append('        <geom name="base_z_axis" type="box" size="0.005 0.005 0.08" pos="0 0 0.04" rgba="0 0 1 1"/>')
        self.xml_parts.append('      </body>')

    def _add_solar_wings(self):
        """Add solar wings (from robot builder)."""
        # Extract satellite config
        satellite_config = getattr(self.robot_params, 'solar_wings', [])

        # Add each solar wing
        for i, wing in enumerate(satellite_config):
            self._add_single_solar_wing(wing, i)

    def _add_single_solar_wing(self, wing_config, index: int):
        """Add a single solar wing."""
        wing_name = f"solar_wing_{wing_config.axis}_{index}"

        self.xml_parts.append(f'      <!-- Solar Wing ({wing_config.axis}) -->')

        # Wing body
        mount_pos_x = wing_config.position[0]
        mount_pos_y = wing_config.position[1]
        mount_pos_z = wing_config.position[2]
        self.xml_parts.append(f'      <body name="{wing_name}" pos="{mount_pos_x} {mount_pos_y} {mount_pos_z}">')

        # Deployment joint
        deployment_damping = wing_config.hinge_damping * 0.3
        self.xml_parts.append(
            f'        <joint name="{wing_name}_deployment" type="hinge" axis="0 0 1" '
            f'limited="true" range="{wing_config.deployment_angle} {wing_config.max_deployment_angle}" '
            f'damping="{deployment_damping}" />'
        )

        # Store initial position
        self.initial_joint_positions[f"{wing_name}_deployment"] = 0.0

        # Add panels (simplified version - for now just one panel)
        panel_mass = wing_config.get_total_mass() / wing_config.num_panels

        wing_direction = -1 if wing_config.axis == "left" else 1
        if wing_config.axis == "right":
            rgba = "0.5 0.0 1.0 1"  # Purple
        else:
            rgba = "0.0 0.8 1.0 1"  # Blue

        for panel_idx in range(wing_config.num_panels):
            panel_name = f"{wing_name}_panel{panel_idx}"

            # For folded state (accordion), panels extend in Y direction
            if panel_idx == 0:
                y_pos = wing_direction * wing_config.panel_width / 2
            else:
                y_pos = wing_direction * wing_config.panel_width

            indent = '        ' + '  ' * panel_idx
            self.xml_parts.append(f'{indent}<body name="{panel_name}" pos="0 {y_pos} 0">')

            # Add hinge joint (except for Panel0)
            if panel_idx > 0:
                hinge_name = f"{wing_name}_hinge{panel_idx-1}_{panel_idx}"
                wing_direction = -1 if wing_config.axis == "left" else 1
                hinge_y_pos = -wing_direction * wing_config.panel_width / 2

                fold_range = np.pi
                if (panel_idx - 1) % 2 == 0:
                    range_str = f"0 {fold_range}"
                else:
                    range_str = f"-{fold_range} 0"

                hinge_damping = wing_config.hinge_damping * 0.5
                self.xml_parts.append(
                    f'{indent}  <joint name="{hinge_name}" type="hinge" pos="0 {hinge_y_pos} 0" '
                    f'axis="0 0 1" limited="true" range="{range_str}" '
                    f'damping="{hinge_damping}" />'
                )

                # Store initial position (folded state - accordion stacking)
                if (panel_idx - 1) % 2 == 0:
                    # Even hinges: fold to max (π)
                    self.initial_joint_positions[hinge_name] = np.pi
                else:
                    # Odd hinges: fold to min (-π)
                    self.initial_joint_positions[hinge_name] = -np.pi

            # Panel geometry
            self.xml_parts.append(
                f'{indent}  <geom name="{panel_name}_geom" type="box" '
                f'size="{wing_config.panel_thickness/2} {wing_config.panel_width/2} {wing_config.panel_length/2}" '
                f'mass="{panel_mass}" material="solar_mat" rgba="{rgba}"/>'
            )

            # Add local coordinate axes for debugging
            # X axis (red) - extends along local X (now the panel length direction)
            self.xml_parts.append(f'{indent}  <geom name="{panel_name}_axis_x" type="box" size="0.1 0.008 0.008" pos="0.05 0 0" rgba="1 0 0 1" contype="0" conaffinity="0"/>')
            # Y axis (green) - extends along local Y
            self.xml_parts.append(f'{indent}  <geom name="{panel_name}_axis_y" type="box" size="0.008 0.1 0.008" pos="0 0.05 0" rgba="0 1 0 1" contype="0" conaffinity="0"/>')
            # Z axis (blue) - extends along local Z (hinge axis)
            self.xml_parts.append(f'{indent}  <geom name="{panel_name}_axis_z" type="box" size="0.008 0.008 0.1" pos="0 0 0.05" rgba="0 0 1 1" contype="0" conaffinity="0"/>')

        # Close all panel bodies (in reverse order) and the wing body
        for panel_idx in range(wing_config.num_panels - 1, -1, -1):
            indent = '        ' + '  ' * panel_idx
            self.xml_parts.append(f'{indent}</body>')
        # Close wing body
        self.xml_parts.append('      </body>')

    def _add_manipulator_chain_with_astromesh(self):
        """Add manipulator chain with AstroMesh at the end."""
        manipulator_config = getattr(self.robot_params, 'manipulator_config', None)
        if manipulator_config is None:
            return

        # Determine which link to attach AstroMesh to
        attach_link = self.config.attach_to_arm_link
        if attach_link == -1:
            attach_link = manipulator_config.num_joints - 1

        # Add manipulator links (chain structure, not nested)
        # First link is child of base, subsequent links are children of previous link
        for i in range(manipulator_config.num_joints):
            self._add_manipulator_link(i, manipulator_config)

            # If this is the attachment link, add AstroMesh (if enabled)
            if i == attach_link and self.astromesh_config is not None:
                # Calculate indent based on link depth
                link_indent = '      ' + '  ' * i
                self._add_connector_2dof(link_indent)
                self._add_astromesh_hub(link_indent)
                self._add_umbrella_ribs(link_indent)

                # Close hub, connector bodies, and the link itself
                self.xml_parts.append(f'{link_indent}            </body>')  # astromesh_hub
                self.xml_parts.append(f'{link_indent}          </body>')  # connector_2dof_Z
                self.xml_parts.append(f'{link_indent}        </body>')  # connector_2dof_Y

            # Close current link (all links need to be closed)
            link_indent = '      ' + '  ' * i
            self.xml_parts.append(f'{link_indent}</body>')  # Close arm_link_i

            # If we just attached AstroMesh, stop adding more links
            if i == attach_link:
                break

    def _add_manipulator_link(self, link_idx: int, manipulator_config):
        """Add a single manipulator link."""
        link_length = manipulator_config.link_lengths[link_idx]
        link_mass = manipulator_config.link_masses[link_idx]
        joint_axis = manipulator_config.joint_axes[link_idx]

        # Body position
        if link_idx == 0:
            # First link at base vertex
            x_pos = -0.05
            y_pos = 0.10
            z_pos = 0.20
        else:
            # Subsequent links at end of parent
            prev_length = manipulator_config.link_lengths[link_idx - 1]
            x_pos = 0.0
            y_pos = 0.0
            z_pos = prev_length

        indent = '      ' + '  ' * link_idx
        self.xml_parts.append(f'{indent}<body name="arm_link_{link_idx}" pos="{x_pos} {y_pos} {z_pos}">')

        # Add hinge joint
        joint = self.robot_params.joint_params[link_idx]
        self.xml_parts.append(
            f'{indent}  <joint name="arm_joint_{link_idx}" type="hinge" '
            f'axis="{joint_axis[0]} {joint_axis[1]} {joint_axis[2]}" '
            f'limited="true" range="{joint.limits[0]} {joint.limits[1]}"/>'
        )

        # Store initial position (folded state)
        if hasattr(manipulator_config, 'get_folded_joint_angles'):
            folded_angles = manipulator_config.get_folded_joint_angles()
            self.initial_joint_positions[f"arm_joint_{link_idx}"] = folded_angles[link_idx]

        # Link geometry
        radius = 0.01
        rgba = "1.0 0.5 0.0 1"  # Orange
        self.xml_parts.append(
            f'{indent}  <geom name="arm_link_{link_idx}_geom" type="box" '
            f'size="{radius} {radius} {link_length/2.0}" '
            f'pos="0 0 {link_length/2.0}" '
            f'mass="{link_mass}" material="link_mat" rgba="{rgba}"/>'
        )

    def _add_connector_2dof(self, link_indent: str = '        '):
        """Add 2 DOF joint connecting manipulator to AstroMesh Hub."""
        config = self.astromesh_config

        # Joint Y body (Pitch)
        self.xml_parts.append(f'{link_indent}<body name="connector_2dof_Y" pos="0 0 0">')
        self.xml_parts.append(
            f'{link_indent}  <joint name="connector_2dof_Y" type="hinge" '
            f'axis="0 1 0" range="{self.config.connector_joint_y_range[0]} {self.config.connector_joint_y_range[1]}"/>'
        )
        self.xml_parts.append(
            f'{link_indent}  <geom name="connector_2dof_Y_geom" type="sphere" size="0.01" mass="0.01"/>'
        )

        # Joint Z body (Yaw)
        self.xml_parts.append(f'{link_indent}  <body name="connector_2dof_Z" pos="0 0 0">')
        self.xml_parts.append(
            f'{link_indent}  <joint name="connector_2dof_Z" type="hinge" '
            f'axis="0 0 1" range="{self.config.connector_joint_z_range[0]} {self.config.connector_joint_z_range[1]}"/>'
        )
        self.xml_parts.append(
            f'{link_indent}  <geom name="connector_2dof_Z_geom" type="sphere" size="0.01" mass="0.01"/>'
        )

    def _add_astromesh_hub(self, link_indent: str = '        '):
        """Add AstroMesh Hub as child of connector joint."""
        config = self.astromesh_config
        offset = self.config.hub_offset

        self.xml_parts.append(f'{link_indent}  <body name="astromesh_hub" pos="{offset[0]} {offset[1]} {offset[2]}">')

        # Hub geometry
        self.xml_parts.append(
            f'{link_indent}    <geom name="hub_geom" type="cylinder" '
            f'size="{config.hub_radius} {config.hub_radius * 0.5}" '
            f'mass="{config.hub_mass}" material="hub_material"/>'
        )

    def _add_umbrella_ribs(self, link_indent: str = '        '):
        """Add umbrella ribs as children of hub."""
        if self.astromesh_config is None:
            return

        num_ribs = self.astromesh_config.ribs_count
        rib_config = self.astromesh_config.rib_config

        if rib_config is None:
            return

        # Add each rib
        for i in range(num_ribs):
            self._add_single_umbrella_rib(i, num_ribs, rib_config, link_indent)

    def _add_single_umbrella_rib(self, rib_index: int, total_ribs: int, rib_config, link_indent: str = '        '):
        """Add a single umbrella rib."""
        rib_name = f"rib_{rib_index}"

        # Calculate radial angle
        angle_offset = 2 * np.pi * rib_index / total_ribs
        start_pos_x = self.astromesh_config.hub_radius * np.cos(angle_offset)
        start_pos_y = self.astromesh_config.hub_radius * np.sin(angle_offset)

        # Quaternion for rib orientation
        half_angle = angle_offset / 2
        qz_w = np.cos(half_angle)
        qz_x = 0.0
        qz_y = 0.0
        qz_z = np.sin(half_angle)

        half_pi_2 = (-np.pi / 2) / 2
        qy_w = np.cos(half_pi_2)
        qy_x = 0.0
        qy_y = np.sin(half_pi_2)
        qy_z = 0.0

        quat_w = qz_w * qy_w - qz_x * qy_x - qz_y * qy_y - qz_z * qy_z
        quat_x = qz_w * qy_x + qz_x * qy_w + qz_y * qy_z - qz_z * qy_y
        quat_y = qz_w * qy_y - qz_x * qy_z + qz_y * qy_w + qz_z * qy_x
        quat_z = qz_w * qy_z + qz_x * qy_y - qz_y * qy_x + qz_z * qy_w

        # Link1
        self.xml_parts.append(f'{link_indent}      <body name="{rib_name}_link1" '
                             f'pos="{start_pos_x:.6f} {start_pos_y:.6f} 0.0" '
                             f'quat="{quat_w:.6f} {quat_x:.6f} {quat_y:.6f} {quat_z:.6f}">')

        hinge1_min, hinge1_max = self.astromesh_config.hinge1_range
        hinge1_ref = self.astromesh_config.hinge_ref
        self.xml_parts.append(f'{link_indent}        <joint name="{rib_name}_hinge1" type="hinge" axis="0 -1 0" '
                             f'range="{hinge1_min:.4f} {hinge1_max:.4f}" '
                             f'ref="{hinge1_ref:.4f}" '
                             f'stiffness="{self.astromesh_config.hinge_stiffness:.1f}" '
                             f'damping="{self.astromesh_config.hinge_damping:.1f}"/>')

        l1_half = rib_config.link1_length / 2
        l1_radius = rib_config.link_radius
        self.xml_parts.append(f'{link_indent}        <geom name="{rib_name}_link1_geom" type="box" '
                             f'pos="{l1_half:.4f} 0 0" '
                             f'size="{l1_half:.4f} {l1_radius:.4f} {l1_radius:.4f}" '
                             f'material="truss_material" mass="{rib_config.link_mass:.4f}"/>')

        # Link2
        self.xml_parts.append(f'{link_indent}        <body name="{rib_name}_link2" '
                             f'pos="{rib_config.link1_length:.4f} 0 0" '
                             f'quat="0 0 1 0">')

        hinge2_min, hinge2_max = self.astromesh_config.hinge2_range
        hinge2_ref = self.astromesh_config.hinge_ref
        self.xml_parts.append(f'{link_indent}          <joint name="{rib_name}_hinge2" type="hinge" axis="0 1 0" '
                             f'range="{hinge2_min:.4f} {hinge2_max:.4f}" '
                             f'ref="{hinge2_ref:.4f}" '
                             f'stiffness="{self.astromesh_config.hinge_stiffness:.1f}" '
                             f'damping="{self.astromesh_config.hinge_damping:.1f}"/>')

        l2_half = rib_config.link2_length / 2
        self.xml_parts.append(f'{link_indent}          <geom name="{rib_name}_link2_geom" type="box" '
                             f'pos="{l2_half:.4f} 0 0" '
                             f'size="{l2_half:.4f} {l1_radius:.4f} {l1_radius:.4f}" '
                             f'material="truss_material" mass="{rib_config.link_mass:.4f}"/>')

        # Link3
        self.xml_parts.append(f'{link_indent}          <body name="{rib_name}_link3" '
                             f'pos="{rib_config.link2_length:.4f} 0 0" '
                             f'quat="0 0 1 0">')

        hinge3_min, hinge3_max = self.astromesh_config.hinge3_range
        hinge3_ref = self.astromesh_config.hinge_ref
        self.xml_parts.append(f'{link_indent}            <joint name="{rib_name}_hinge3" type="hinge" axis="0 -1 0" '
                             f'range="{hinge3_min:.4f} {hinge3_max:.4f}" '
                             f'ref="{hinge3_ref:.4f}" '
                             f'stiffness="{self.astromesh_config.hinge_stiffness:.1f}" '
                             f'damping="{self.astromesh_config.hinge_damping:.1f}"/>')

        l3_half = rib_config.link3_length / 2
        self.xml_parts.append(f'{link_indent}            <geom name="{rib_name}_link3_geom" type="box" '
                             f'pos="{l3_half:.4f} 0 0" '
                             f'size="{l3_half:.4f} {l1_radius:.4f} {l1_radius:.4f}" '
                             f'material="truss_material" mass="{rib_config.link_mass:.4f}"/>')

        # Anchor point
        self.xml_parts.append(f'{link_indent}            <geom name="{rib_name}_anchor" type="sphere" '
                             f'pos="{rib_config.link3_length:.4f} 0 0" '
                             f'size="{self.astromesh_config.anchor_radius:.4f}" '
                             f'material="hub_material" mass="{self.astromesh_config.anchor_mass:.4f}"/>')

        # Close bodies
        self.xml_parts.append(f'{link_indent}          </body>')  # link3
        self.xml_parts.append(f'{link_indent}        </body>')  # link2
        self.xml_parts.append(f'{link_indent}      </body>')  # link1

    def _add_assets(self):
        """Add assets."""
        self.xml_parts.append('  <asset>')

        # Materials
        self.xml_parts.append('    <material name="body_mat" rgba="1.0 0.84 0.0 1"/>')
        self.xml_parts.append('    <material name="link_mat" rgba="0.6 0.6 0.6 1"/>')
        self.xml_parts.append('    <material name="joint_mat" rgba="0.8 0.3 0.3 1"/>')
        self.xml_parts.append('    <texture name="solar_cell" type="2d" builtin="checker" width="64" height="64" rgb1="0.2 0.2 0.2" rgb2="0.1 0.1 0.1" />')
        self.xml_parts.append('    <material name="solar_mat" texture="solar_cell" texrepeat="20 8" rgba="0.0 0.8 1.0 1" />')
        self.xml_parts.append('    <material name="solar_mat_purple" texture="solar_cell" texrepeat="20 8" rgba="0.5 0.0 1.0 1" />')
        self.xml_parts.append('    <material name="truss_material" rgba="0.3 0.3 0.3 1.0"/>')
        self.xml_parts.append('    <material name="hub_material" rgba="0.5 0.5 0.6 1.0"/>')

        # Add reflector mesh asset
        self._add_reflector_mesh_asset()

        self.xml_parts.append('  </asset>')

    def _add_reflector_mesh_asset(self):
        """Generate and add reflector mesh asset."""
        if self.astromesh_config is None:
            return

        from ..models.umbrella_rib import UmbrellaRib

        ribs_count = self.astromesh_config.ribs_count
        rib_config = self.astromesh_config.rib_config

        if rib_config is None:
            return

        # Calculate anchor positions for deployed state
        anchors = []
        for i in range(ribs_count):
            rib = UmbrellaRib(rib_config, i)
            angle_offset = 2 * np.pi * i / ribs_count
            hinge1_min, _ = rib_config.hinge1_angle_range
            hinge2_min, _ = rib_config.hinge2_angle_range
            hinge3_min, _ = rib_config.hinge3_angle_range
            rib.set_hinge_angles(hinge1_min, hinge2_min, hinge3_min)
            anchor_pos = rib.get_anchor_position(angle_offset)
            anchors.append(anchor_pos)

        anchors = np.array(anchors)

        reflector_center = np.array([0.0, 0.0, self.astromesh_config.reflector_center_z])
        reflector_radius = self.astromesh_config.reflector_radius

        curvature = self.astromesh_config.reflector_curvature
        adjusted_center_z = self.astromesh_config.reflector_adjusted_center_z

        fitter = EllipticalParaboloidFitter()

        # Create anchor points for fitting
        fitting_anchors = anchors.copy()
        radii = np.sqrt(fitting_anchors[:, 0]**2 + fitting_anchors[:, 1]**2)
        for i in range(len(fitting_anchors)):
            r = radii[i]
            fitting_anchors[i, 2] = curvature * (r / reflector_radius)**2 + adjusted_center_z

        fitter.fit(fitting_anchors)

        # Generate mesh
        generator = ReflectorMeshGenerator(
            radial_segments=self.astromesh_config.reflector_radial_segments,
            angular_segments=self.astromesh_config.reflector_angular_segments
        )
        vertices, faces = generator.generate(fitter, reflector_radius)

        # Flatten vertices
        v_flat = vertices.flatten()
        v_str = ' '.join(f'{v:.6f}' for v in v_flat)

        # Flatten faces
        f_flat = faces.flatten()
        f_str = ' '.join(f'{int(f)}' for f in f_flat)

        mesh_name = "reflector_mesh"
        mesh_asset_xml = f'        <mesh name="{mesh_name}"\n' \
                         f'              vertex="{v_str}"\n' \
                         f'              face="{f_str}"/>'

        self._reflector_mesh_name = mesh_name
        self.xml_parts.append(mesh_asset_xml)

    def _add_reflector_geom(self):
        """Add reflector geom (visual-only)."""
        if self.astromesh_config is None:
            return

        if not hasattr(self, '_reflector_mesh_name'):
            return

        mesh_name = self._reflector_mesh_name

        geom_xml = f'    <geom name="reflector_geom"\n' \
                  f'          type="mesh"\n' \
                  f'          mesh="{mesh_name}"\n' \
                  f'          contype="0"\n' \
                  f'          conaffinity="0"\n' \
                  f'          rgba="{self.astromesh_config.mesh_rgba[0]:.2f} {self.astromesh_config.mesh_rgba[1]:.2f} {self.astromesh_config.mesh_rgba[2]:.2f} {self.astromesh_config.mesh_rgba[3]:.2f}"/>'

        self.xml_parts.append(geom_xml)

    def _add_actuators(self):
        """Add actuators."""
        self.xml_parts.append('  <actuator>')

        # Note: velocity actuators for floating base are disabled
        # since base is currently fixed (no freejoint)
        # TODO: Re-enable when implementing floating base control

        # Only add actuators if there are solar wings
        if self.robot_params is None:
            self.xml_parts.append('  </actuator>')
            return

        satellite_config = getattr(self.robot_params, 'solar_wings', [])
        if not satellite_config:
            self.xml_parts.append('  </actuator>')
            return

        for i, wing in enumerate(satellite_config):
            wing_name = f"solar_wing_{wing.axis}_{i}"

            # Deployment joint actuator
            actuator_name = f"{wing_name}_deployment_act"
            joint_name = f"{wing_name}_deployment"
            deployment_force = 30.0  # Fixed reasonable value
            self.xml_parts.append(f'    <motor name="{actuator_name}" gear="{deployment_force}" ctrllimited="true" ctrlrange="-{deployment_force} {deployment_force}" joint="{joint_name}" />')

            # Hinge actuators
            if not wing.is_flexible:
                for panel_idx in range(1, wing.num_panels):
                    hinge_name = f"{wing_name}_hinge{panel_idx-1}_{panel_idx}"
                    actuator_name = f"{wing_name}_hinge{panel_idx-1}_{panel_idx}_act"
                    hinge_force = 50.0  # Fixed reasonable value for control
                    self.xml_parts.append(f'    <motor name="{actuator_name}" gear="{hinge_force}" ctrllimited="true" ctrlrange="-500.0 500.0" joint="{hinge_name}" />')

        self.xml_parts.append('  </actuator>')

    def _add_collision_filtering(self):
        """Add collision filtering."""
        # Exclude collisions between ribs
        num_ribs = self.astromesh_config.ribs_count
        if num_ribs > 1:
            for i in range(num_ribs):
                for j in range(i + 1, num_ribs):
                    for link1 in ['link1', 'link2', 'link3']:
                        for link2 in ['link1', 'link2', 'link3']:
                            # Use simple body names (hub:rib_i_linkj)
                            self.xml_parts.append(
                                f'  <exclude body1="hub:rib_{i}_{link1}" body2="hub:rib_{j}_{link2}"/>'
                            )

    def _close_mujoco(self):
        """Close MuJoCo XML."""
        self.xml_parts.append('</mujoco>')


def create_integrated_system_model(config: IntegratedSystemConfig) -> mujoco.MjModel:
    """Convenience function to create integrated system model.

    Args:
        config: IntegratedSystemConfig instance

    Returns:
        Compiled MuJoCo MjModel instance
    """
    builder = IntegratedAstroMeshSystemBuilder(config)
    return builder.build()
