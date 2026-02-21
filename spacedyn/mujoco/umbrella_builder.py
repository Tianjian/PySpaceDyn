"""MuJoCo model builder for AstroMesh with umbrella-style ribs."""

import numpy as np
from typing import Optional, List, Dict, TYPE_CHECKING

try:
    import mujoco
    MUJOCO_AVAILABLE = True
except ImportError:
    MUJOCO_AVAILABLE = False
    if TYPE_CHECKING:
        import mujoco

from ..models.astromesh_config import AstroMeshConfig
from ..utils.reflector_mesh import (
    EllipticalParaboloidFitter,
    ReflectorMeshGenerator,
    create_reflector_mesh_from_anchors,
    generate_mujoco_mesh_asset,
    generate_mujoco_geom
)


class UmbrellaAstroMeshBuilder:
    """Builder for creating MuJoCo models of AstroMesh with umbrella-style ribs."""

    def __init__(self, config: AstroMeshConfig):
        """Initialize AstroMesh builder.

        Args:
            config: AstroMeshConfig instance (with rib_config for umbrella design)
        """
        if not MUJOCO_AVAILABLE:
            raise ImportError(
                "MuJoCo is not installed. Install it with: pip install mujoco"
            )

        self.config = config
        self.xml_parts = []

    def build(self) -> mujoco.MjModel:
        """Build MuJoCo model from AstroMesh configuration.

        Returns:
            Compiled MuJoCo MjModel instance
        """
        xml_str = self._build_xml()
        model = mujoco.MjModel.from_xml_string(xml_str)

        # Set default qpos0 to stowed state (1.5)
        # With ref=0.0, qpos=1.5 gives rotation = 1.5-0 = 1.5 rad (folded)
        # With ref=0.0, qpos=0 gives rotation = 0-0 = 0 rad (deployed)
        # We use MAX angle (1.5) for stowed state
        model.qpos0[:] = model.jnt_range[:, 1]  # Use max angle (1.5) for all joints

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

        # Assets
        self._add_assets()

        # World body
        self._add_world_body()

        # Collision filtering
        self._add_collision_filtering()

        # Build XML string
        return '\n'.join(self.xml_parts)

    def _add_header(self):
        """Add XML header."""
        self.xml_parts.append('<?xml version="1.0" ?>')
        self.xml_parts.append('<mujoco>')

    def _add_compiler(self):
        """Add compiler settings."""
        self.xml_parts.append('  <compiler angle="radian" coordinate="local" inertiafromgeom="auto"/>')

    def _add_collision_filtering(self):
        """Add collision filtering between ribs."""
        # Exclude collisions between ribs to prevent self-collision
        # Note: MuJoCo exclude tag format is <exclude body1="..." body2="..."/>
        num_ribs = self.config.ribs_count
        if num_ribs > 1:
            for i in range(num_ribs):
                for j in range(i + 1, num_ribs):
                    # Exclude all link combinations between different ribs
                    for link1 in ['link1', 'link2', 'link3']:
                        for link2 in ['link1', 'link2', 'link3']:
                            self.xml_parts.append(
                                f'  <exclude body1="hub:rib_{i}_{link1}" body2="hub:rib_{j}_{link2}"/>'
                            )

    def _add_options(self):
        """Add simulation options."""
        self.xml_parts.append('  <option>')
        self.xml_parts.append('    <flag gravity="enable" contact="enable"/>')
        self.xml_parts.append('  </option>')

    def _add_assets(self):
        """Add assets (materials, textures, meshes)."""
        self.xml_parts.append('  <asset>')

        # Material for truss
        self.xml_parts.append('    <material name="truss_material" '
                             'rgba="0.3 0.3 0.3 1.0"/>')

        # Material for reflector mesh
        self.xml_parts.append(f'    <material name="mesh_material" '
                             f'rgba="{" ".join(map(str, self.config.mesh_rgba))}"/>')

        # Material for hub
        self.xml_parts.append('    <material name="hub_material" '
                             'rgba="0.5 0.5 0.6 1.0"/>')

        # Add reflector mesh asset
        self._add_reflector_mesh_asset()

        self.xml_parts.append('  </asset>')

    def _add_world_body(self):
        """Add world body and AstroMesh structure."""
        self.xml_parts.append('  <worldbody>')

        # Add hub with umbrella ribs
        self._add_hub_with_umbrella_ribs()

        # Add reflector mesh geom (mesh asset already added in _add_assets)
        self._add_reflector_geom()

        self.xml_parts.append('  </worldbody>')

        # Close mujoco tag
        self.xml_parts.append('</mujoco>')

    def _add_hub_with_umbrella_ribs(self):
        """Add central hub with umbrella-style ribs.

        Creates 6 umbrella ribs, each with 3 hinge-connected links.

        If rib_joint_enabled=True, adds a 2 DOF joint at rib_0's anchor point
        to control the entire AstroMesh orientation.
        """
        num_ribs = self.config.ribs_count
        if num_ribs < 3:
            raise ValueError(f"Must have at least 3 ribs, got {num_ribs}")

        if self.config.rib_config is None:
            raise ValueError("rib_config must be set in AstroMeshConfig")

        rib_config = self.config.rib_config

        # Start hub body
        self.xml_parts.append('    <body name="hub" pos="0 0 0">')

        # Hub geom
        self.xml_parts.append(f'      <geom name="hub_geom" type="cylinder" '
                             f'size="{self.config.hub_radius} {self.config.hub_radius * 0.5}" '
                             f'material="hub_material" mass="{self.config.hub_mass}"/>')

        # Note: Hub freejoint removed to prevent hub from drifting during deployment
        # The hub is now fixed at (0,0,0), ribs deploy from fixed hub position

        # Add each umbrella rib
        for i in range(num_ribs):
            self._add_umbrella_rib(i, num_ribs, rib_config)

        # Add rib-end 2 DOF joints if enabled (Phase 4)
        # These joints connect to rib_0's anchor point and control AstroMesh orientation
        if self.config.rib_joint_enabled:
            self._add_rib_joints()

        # Close hub body
        self.xml_parts.append('    </body>')

    def _add_umbrella_rib(self, rib_index: int, total_ribs: int, rib_config):
        """Add a single umbrella rib with 3 hinge-connected links.

        Each rib extends from the hub and consists of:
            Hub --[hinge1]--> Link1 --[hinge2]--> Link2 --[lock]--> Link3 --> Anchor

        Ribs are positioned at different angles around the hub (e.g., 0°, 60°, 120°, ...)
        Each body's local X axis points in the radial direction (using quaternion rotation).
        The hinge axes alternate between Y and -Y (tangential) to create alternating
        joint connections, allowing the rib to fold compactly like an umbrella.

        Note on MuJoCo joint syntax:
        - Joints are defined INSIDE the child body (not parent body)
        - A joint defined in Link1 represents the connection between Hub and Link1
        - This is the standard MuJoCo syntax: child body defines its relationship to parent

        Args:
            rib_index: Rib index (0 to n-1)
            total_ribs: Total number of ribs
            rib_config: UmbrellaRibConfig instance
        """
        rib_name = f"rib_{rib_index}"

        # Calculate radial angle for this rib (60° intervals for 6 ribs)
        angle_offset = 2 * np.pi * rib_index / total_ribs

        # Position at hub edge in world coordinates
        start_pos_x = self.config.hub_radius * np.cos(angle_offset)
        start_pos_y = self.config.hub_radius * np.sin(angle_offset)

        # All hinges use -Y axis for downward folding
        #
        # Right-hand rule for -Y axis:
        #   Positive rotation: from +Z toward -X (downward) ✓
        #   Negative rotation: from +Z toward +X (upward)
        #
        # In MuJoCo: actual_rotation = qpos - ref
        # For all hinges: ref = config.hinge_ref, range = from config
        # - qpos=0: rotation = 0-ref (upward, deployed)
        # - qpos=ref: rotation = 0 rad (horizontal)
        # - qpos=max: rotation = max-ref (downward/stowed)
        #
        # Use hinge ranges from configuration
        hinge1_range = self.config.hinge1_range
        hinge2_range = self.config.hinge2_range
        hinge3_range = self.config.hinge3_range

        hinge1_ref = self.config.hinge_ref
        hinge2_ref = self.config.hinge_ref
        hinge3_ref = self.config.hinge_ref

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
        # Axis is -Y in Link1's local frame (tangential direction) - negative rotation direction
        hinge1_min, hinge1_max = hinge1_range
        self.xml_parts.append(f'        <!-- Hinge1: Hub -> Link1 connection (defined in Link1 body per MuJoCo syntax) -->')
        self.xml_parts.append(f'        <joint name="{rib_name}_hinge1" type="hinge" axis="0 -1 0" '
                             f'range="{hinge1_min:.4f} {hinge1_max:.4f}" '
                             f'ref="{hinge1_ref:.4f}" '
                             f'stiffness="{self.config.hinge_stiffness:.1f}" damping="{self.config.hinge_damping:.1f}"/>')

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
        hinge2_min, hinge2_max = hinge2_range
        self.xml_parts.append(f'          <!-- Hinge2: Link1 -> Link2 connection (defined in Link2 body per MuJoCo syntax) -->')
        self.xml_parts.append(f'          <joint name="{rib_name}_hinge2" type="hinge" axis="0 1 0" '
                             f'range="{hinge2_min:.4f} {hinge2_max:.4f}" '
                             f'ref="{hinge2_ref:.4f}" '
                             f'stiffness="{self.config.hinge_stiffness:.1f}" damping="{self.config.hinge_damping:.1f}"/>')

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
        hinge3_min, hinge3_max = hinge3_range
        self.xml_parts.append(f'            <!-- Hinge3: Link2 -> Link3 connection (defined in Link3 body per MuJoCo syntax) -->')
        self.xml_parts.append(f'            <joint name="{rib_name}_hinge3" type="hinge" axis="0 -1 0" '
                             f'range="{hinge3_min:.4f} {hinge3_max:.4f}" '
                             f'ref="{hinge3_ref:.4f}" '
                             f'stiffness="{self.config.hinge_stiffness:.1f}" damping="{self.config.hinge_damping:.1f}"/>')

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
                             f'size="{self.config.anchor_radius:.4f}" '
                             f'material="hub_material" mass="{self.config.anchor_mass:.4f}"/>')

        # Close all bodies
        self.xml_parts.append(f'          </body>')  # link3
        self.xml_parts.append(f'        </body>')  # link2
        self.xml_parts.append(f'      </body>')  # link1

    def _add_rib_joints(self):
        """Add 2 DOF joints at rib_0's anchor point (Phase 4).

        Creates a 2 DOF joint system:
        - Joint Y (Pitch): Rotates around world Y axis
        - Joint Z (Yaw): Rotates around world Z axis

        These joints are attached to rib_0's anchor point and control
        the entire AstroMesh orientation. When these joints rotate,
        the hub and all ribs rotate together.

        Structure:
        rib_0_link3 -> rib_joint_Y -> rib_joint_Z -> astromesh_pivot
        (all ribs and hub are children of astromesh_pivot when enabled)

        Note: When rib_joint_enabled=True, the hub structure needs to be
        reorganized so that all ribs are children of a pivot body, which is
        then controlled by the 2 DOF joints.
        """
        # For now, we add a simplified version where joints are at world origin
        # This is a Phase 4 incremental implementation
        # Full implementation would require restructuring the body hierarchy

        # Joint Y: Pitch around Y axis
        joint_y_min, joint_y_max = self.config.rib_joint_y_range
        joint_y_ref = self.config.rib_joint_y_ref
        self.xml_parts.append('    <!-- Rib-end Joint Y: Pitch (rotates around Y axis) -->')
        self.xml_parts.append('    <body name="rib_joint_Y_body" pos="0 0 0">')
        self.xml_parts.append(f'      <joint name="rib_joint_Y" type="hinge" axis="0 1 0" '
                             f'range="{joint_y_min:.4f} {joint_y_max:.4f}" '
                             f'ref="{joint_y_ref:.4f}" '
                             f'stiffness="{self.config.rib_joint_stiffness:.1f}" '
                             f'damping="{self.config.rib_joint_damping:.1f}"/>')
        # Add mass to joint body
        self.xml_parts.append('      <geom name="rib_joint_Y_geom" type="sphere" size="0.01" mass="0.01"/>')

        # Joint Z: Yaw around Z axis (child of joint Y)
        joint_z_min, joint_z_max = self.config.rib_joint_z_range
        joint_z_ref = self.config.rib_joint_z_ref
        self.xml_parts.append('      <body name="rib_joint_Z_body" pos="0 0 0">')
        self.xml_parts.append(f'        <joint name="rib_joint_Z" type="hinge" axis="0 0 1" '
                             f'range="{joint_z_min:.4f} {joint_z_max:.4f}" '
                             f'ref="{joint_z_ref:.4f}" '
                             f'stiffness="{self.config.rib_joint_stiffness:.1f}" '
                             f'damping="{self.config.rib_joint_damping:.1f}"/>')
        # Add mass to joint body
        self.xml_parts.append('        <geom name="rib_joint_Z_geom" type="sphere" size="0.01" mass="0.01"/>')

        # Close joint Z body and joint Y body
        self.xml_parts.append('      </body>')  # joint_Z_body
        self.xml_parts.append('    </body>')  # joint_Y_body


def set_stowed_state(model: mujoco.MjModel, data: mujoco.MjData):
    """Set all rib joints to stowed (folded) state.

    For umbrella rib design with -Y axis hinges:
    - Hinge1 (-Y axis): range (0.0, 1.5), ref=0.0 → qpos=1.5, rotation=+1.5 (downward)
    - Hinge2 (-Y axis): range (0.0, 1.5), ref=0.0 → qpos=1.5, rotation=+1.5 (downward)
    - Hinge3 (-Y axis): range (0.0, 1.5), ref=0.0 → qpos=1.5, rotation=+1.5 (downward)

    MuJoCo rotation formula: actual_rotation = qpos - ref
    Right-hand rule for -Y axis:
    - Positive rotation: from +Z toward -X (downward)

    Args:
        model: MuJoCo model
        data: MuJoCo data to modify
    """
    for i in range(model.njnt):
        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        if joint_name and ('hinge' in joint_name):
            # All hinges use MAX angle (1.5) for stowed state (downward fold)
            data.qpos[i] = model.jnt_range[i, 1]


def create_umbrella_astromesh_model(config: AstroMeshConfig) -> mujoco.MjModel:
    """Convenience function to create AstroMesh MuJoCo model with umbrella ribs.

    Args:
        config: AstroMeshConfig instance (with rib_config set)

    Returns:
        Compiled MuJoCo MjModel instance
    """
    builder = UmbrellaAstroMeshBuilder(config)
    return builder.build()


# Helper function to add reflector mesh methods to the builder class
def _add_reflector_mesh_methods():
    """Add reflector mesh methods to UmbrellaAstroMeshBuilder class."""

    # Store mesh data for later use
    def _add_reflector_mesh_asset(self):
        """Generate and add reflector mesh asset to XML.

        This method:
        1. Calculates anchor point positions from deployed ribs
        2. Fits an elliptical paraboloid to the anchors
        3. Generates a triangular mesh
        4. Stores mesh data for geom creation
        """
        from ..models.umbrella_rib import UmbrellaRib

        # Create temporary ribs to calculate anchor positions
        ribs_count = self.config.ribs_count
        rib_config = self.config.rib_config

        if rib_config is None:
            return  # Skip if no rib config

        # Calculate anchor positions for deployed state (minimum angle)
        anchors = []
        for i in range(ribs_count):
            rib = UmbrellaRib(rib_config, i)
            # Set to deployed state (min angle)
            angle_offset = 2 * np.pi * i / ribs_count
            hinge1_min, _ = rib_config.hinge1_angle_range
            hinge2_min, _ = rib_config.hinge2_angle_range
            hinge3_min, _ = rib_config.hinge3_angle_range
            rib.set_hinge_angles(hinge1_min, hinge2_min, hinge3_min)
            anchor_pos = rib.get_anchor_position(angle_offset)
            anchors.append(anchor_pos)

        anchors = np.array(anchors)

        # Use reflector parameters from configuration
        reflector_center = np.array([0.0, 0.0, self.config.reflector_center_z])
        reflector_radius = self.config.reflector_radius

        # Create fitter with parabolic surface
        # Use a parabolic curvature
        # Parabolic: z = curvature * (r / radius)^2 + center_z
        # For uniform radial distribution, mean Z ≈ center_z + 0.5 * curvature
        # To have mean Z = reflector_center_z with curvature = reflector_curvature:
        # Empirical adjustment to get mean Z ≈ reflector_center_z
        curvature = self.config.reflector_curvature  # Curvature parameter for parabolic surface
        adjusted_center_z = self.config.reflector_adjusted_center_z  # Empirical adjustment based on testing

        fitter = EllipticalParaboloidFitter()

        # Create anchor points for fitting (parabolic surface at fixed center)
        fitting_anchors = anchors.copy()
        radii = np.sqrt(fitting_anchors[:, 0]**2 + fitting_anchors[:, 1]**2)
        for i in range(len(fitting_anchors)):
            r = radii[i]
            # Parabolic curvature
            fitting_anchors[i, 2] = curvature * (r / reflector_radius)**2 + adjusted_center_z

        fitter.fit(fitting_anchors)

        # Generate mesh
        generator = ReflectorMeshGenerator(
            radial_segments=self.config.reflector_radial_segments,
            angular_segments=self.config.reflector_angular_segments
        )
        vertices, faces = generator.generate(fitter, reflector_radius)

        # Flatten vertices
        v_flat = vertices.flatten()
        v_str = ' '.join(f'{v:.6f}' for v in v_flat)

        # Flatten faces
        f_flat = faces.flatten()
        f_str = ' '.join(f'{int(f)}' for f in f_flat)

        # Generate mesh asset XML
        mesh_name = "reflector_mesh"
        mesh_asset_xml = f'        <mesh name="{mesh_name}"\n' \
                         f'              vertex="{v_str}"\n' \
                         f'              face="{f_str}"/>'

        # Store geom data for later use
        self._reflector_mesh_name = mesh_name

        # Append directly to xml_parts (will be before </asset> in _add_assets)
        self.xml_parts.append(mesh_asset_xml)

    def _add_reflector_geom(self):
        """Add reflector geom to worldbody.

        This adds the geom that references the mesh asset created earlier.
        The reflector is set as visual-only (contype=0, conaffinity=0, no mass, no friction).
        """
        if not hasattr(self, '_reflector_mesh_name'):
            return  # No mesh asset created

        mesh_name = self._reflector_mesh_name

        # Add geom to worldbody as visual-only (no collision, no physics)
        # contype=0: won't initiate collisions
        # conaffinity=0: won't accept/respond to collisions
        # No mass: makes it visual-only (inertiafromgeom="auto" will skip this geom)
        # No friction: not needed for visual-only geom
        geom_xml = f'    <geom name="reflector_geom"\n' \
                  f'          type="mesh"\n' \
                  f'          mesh="{mesh_name}"\n' \
                  f'          contype="0"\n' \
                  f'          conaffinity="0"\n' \
                  f'          rgba="{self.config.mesh_rgba[0]:.2f} {self.config.mesh_rgba[1]:.2f} {self.config.mesh_rgba[2]:.2f} {self.config.mesh_rgba[3]:.2f}"/>'

        self.xml_parts.append(geom_xml)

    # Add methods to class
    UmbrellaAstroMeshBuilder._add_reflector_mesh_asset = _add_reflector_mesh_asset
    UmbrellaAstroMeshBuilder._add_reflector_geom = _add_reflector_geom


# Apply the method addition
_add_reflector_mesh_methods()
