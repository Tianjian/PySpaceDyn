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

        # Build XML string
        return '\n'.join(self.xml_parts)

    def _add_header(self):
        """Add XML header."""
        self.xml_parts.append('<?xml version="1.0" ?>')
        self.xml_parts.append('<mujoco>')

    def _add_compiler(self):
        """Add compiler settings."""
        self.xml_parts.append('  <compiler angle="radian" coordinate="local"/>')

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

        self.xml_parts.append('  </asset>')

    def _add_world_body(self):
        """Add world body and AstroMesh structure."""
        self.xml_parts.append('  <worldbody>')

        # Add hub with umbrella ribs
        self._add_hub_with_umbrella_ribs()

        self.xml_parts.append('  </worldbody>')

        # Close mujoco tag
        self.xml_parts.append('</mujoco>')

    def _add_hub_with_umbrella_ribs(self):
        """Add central hub with umbrella-style ribs.

        Creates 6 umbrella ribs, each with 3 hinge-connected links.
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

        # Hub freejoint
        self.xml_parts.append('      <freejoint name="hub_freejoint"/>')

        # Add each umbrella rib
        for i in range(num_ribs):
            self._add_umbrella_rib(i, num_ribs, rib_config)

        # Close hub body
        self.xml_parts.append('    </body>')

    def _add_umbrella_rib(self, rib_index: int, total_ribs: int, rib_config):
        """Add a single umbrella rib with 3 hinge-connected links.

        Each rib extends from the hub and consists of:
            Link1 --[hinge1]--> Link2 --[hinge2]--> Link3 --[lock]--> Anchor

        Args:
            rib_index: Rib index (0 to n-1)
            total_ribs: Total number of ribs
            rib_config: UmbrellaRibConfig instance
        """
        rib_name = f"rib_{rib_index}"

        # === Link1 (proximal, connected to hub) ===
        self.xml_parts.append(f'      <body name="{rib_name}_link1" pos="0 0 0">')

        # Hinge1: rotates about Y axis in local frame
        min_angle, max_angle = rib_config.hinge1_angle_range
        self.xml_parts.append(f'        <joint name="{rib_name}_hinge1" type="hinge" axis="0 1 0" '
                             f'range="{min_angle:.4f} {max_angle:.4f}" '
                             f'stiffness="10.0" damping="20.0"/>')

        # Link1 geom: box along X axis
        l1_half = rib_config.link1_length / 2
        l1_radius = rib_config.link_radius
        self.xml_parts.append(f'        <geom name="{rib_name}_link1_geom" type="box" '
                             f'pos="{l1_half:.4f} 0 0" '
                             f'size="{l1_half:.4f} {l1_radius:.4f} {l1_radius:.4f}" '
                             f'material="truss_material" mass="{rib_config.link_mass:.4f}"/>')

        # === Link2 (middle) ===
        self.xml_parts.append(f'        <body name="{rib_name}_link2" pos="{rib_config.link1_length:.4f} 0 0">')

        # Hinge2: rotates about Y axis
        min_angle, max_angle = rib_config.hinge2_angle_range
        self.xml_parts.append(f'          <joint name="{rib_name}_hinge2" type="hinge" axis="0 1 0" '
                             f'range="{min_angle:.4f} {max_angle:.4f}" '
                             f'stiffness="10.0" damping="20.0"/>')

        # Link2 geom
        l2_half = rib_config.link2_length / 2
        self.xml_parts.append(f'          <geom name="{rib_name}_link2_geom" type="box" '
                             f'pos="{l2_half:.4f} 0 0" '
                             f'size="{l2_half:.4f} {l1_radius:.4f} {l1_radius:.4f}" '
                             f'material="truss_material" mass="{rib_config.link_mass:.4f}"/>')

        # === Link3 (distal, with locking joint) ===
        self.xml_parts.append(f'          <body name="{rib_name}_link3" pos="{rib_config.link2_length:.4f} 0 0">')

        # Lock joint
        if rib_config.lock_joint_type == "high_damping":
            self.xml_parts.append(f'            <joint name="{rib_name}_lock_joint" type="hinge" axis="0 1 0" '
                                 f'range="0.0 {rib_config.lock_joint_target_angle:.4f}" '
                                 f'stiffness="10.0" damping="{rib_config.lock_joint_damping:.4f}"/>')
        else:  # position control
            self.xml_parts.append(f'            <joint name="{rib_name}_lock_joint" type="hinge" axis="0 1 0" '
                                 f'range="0.0 {rib_config.lock_joint_target_angle:.4f}" '
                                 f'stiffness="100.0" damping="10.0"/>')

        # Link3 geom
        l3_half = rib_config.link3_length / 2
        self.xml_parts.append(f'            <geom name="{rib_name}_link3_geom" type="box" '
                             f'pos="{l3_half:.4f} 0 0" '
                             f'size="{l3_half:.4f} {l1_radius:.4f} {l1_radius:.4f}" '
                             f'material="truss_material" mass="{rib_config.link_mass:.4f}"/>')

        # Anchor point (sphere geom at the end)
        anchor_radius = 0.02
        self.xml_parts.append(f'            <geom name="{rib_name}_anchor" type="sphere" '
                             f'pos="{rib_config.link3_length:.4f} 0 0" '
                             f'size="{anchor_radius:.4f}" '
                             f'material="hub_material" mass="0.01"/>')

        # Close all bodies
        self.xml_parts.append(f'          </body>')  # link3
        self.xml_parts.append(f'        </body>')  # link2
        self.xml_parts.append(f'      </body>')  # link1


def create_umbrella_astromesh_model(config: AstroMeshConfig) -> mujoco.MjModel:
    """Convenience function to create AstroMesh MuJoCo model with umbrella ribs.

    Args:
        config: AstroMeshConfig instance (with rib_config set)

    Returns:
        Compiled MuJoCo MjModel instance
    """
    builder = UmbrellaAstroMeshBuilder(config)
    return builder.build()
