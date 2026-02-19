"""MuJoCo model builder for AstroMesh reflector antenna."""

import numpy as np
from typing import Optional, List, Dict, TYPE_CHECKING

try:
    import mujoco
    MUJOCO_AVAILABLE = True
except ImportError:
    MUJOCO_AVAILABLE = False
    if TYPE_CHECKING:
        import mujoco

from ..models.astromesh_config import AstroMeshConfig, TrussSegmentConfig
from ..models.astromesh_truss import TrussSegment, AstroMeshTruss

# Try to import umbrella rib modules (may not be available yet)
try:
    from ..models.umbrella_rib import UmbrellaRib
    UMBRELLA_RIB_AVAILABLE = True
except ImportError:
    UMBRELLA_RIB_AVAILABLE = False


class AstroMeshBuilder:
    """Builder for creating MuJoCo models of AstroMesh reflector antenna."""

    def __init__(self, config: AstroMeshConfig):
        """Initialize AstroMesh builder.

        Args:
            config: AstroMeshConfig instance
        """
        if not MUJOCO_AVAILABLE:
            raise ImportError(
                "MuJoCo is not installed. Install it with: pip install mujoco"
            )

        self.config = config
        self.xml_parts = []

        # Track created bodies, joints, geoms
        self.bodies = []
        self.joints = []
        self.geoms = []
        self.actuators = []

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

    def _add_reflector_mesh_asset(self):
        """Add elliptical reflector mesh asset."""
        # For now, use a simple ellipse approximation with a cylinder
        # Create vertices for ellipse rim with slight Z variation
        num_vertices = 24
        theta = np.linspace(0, 2 * np.pi, num_vertices, endpoint=False)
        a = self.config.reflector_major_axis / 2  # Semi-major axis
        b = self.config.reflector_minor_axis / 2  # Semi-minor axis

        # Create vertices (two layers: bottom and top for thickness)
        vertices = []
        for t in theta:
            x = a * np.cos(t)
            y = b * np.sin(t)
            z = 0.0
            vertices.append(f"{x:.4f} {y:.4f} {z:.4f}")

        for t in theta:
            x = a * np.cos(t)
            y = b * np.sin(t)
            z = 0.01  # Thin layer
            vertices.append(f"{x:.4f} {y:.4f} {z:.4f}")

        # Create faces (sides between layers)
        faces = []
        for i in range(num_vertices):
            next_i = (i + 1) % num_vertices
            # Side face quad (two triangles)
            faces.append(f"{i} {next_i} {i + num_vertices}")
            faces.append(f"{next_i} {next_i + num_vertices} {i + num_vertices}")

        # Create mesh string
        vertex_str = ' '.join(vertices)
        face_str = ' '.join(faces)

        # Add mesh to assets
        self.xml_parts.append('    <mesh name="reflector_mesh" '
                             f'vertex="{vertex_str}" face="{face_str}"/>')

    def _add_world_body(self):
        """Add world body and AstroMesh structure."""
        self.xml_parts.append('  <worldbody>')

        # Add hub with embedded truss ring
        self._add_hub_with_truss()

        # Add reflector mesh
        self._add_reflector_mesh()

        self.xml_parts.append('  </worldbody>')

        # Close mujoco tag
        self.xml_parts.append('</mujoco>')

    def _add_hub_with_truss(self):
        """Add central hub with radial truss segments.

        Creates a radial structure where truss segments extend from hub to
        elliptical reflector edge. Each segment reaches the ellipse edge at
        its specific angle.
        """
        num_segments = self.config.truss_segments

        # Start hub body
        self.xml_parts.append('    <body name="hub" pos="0 0 0">')

        # Hub geom
        self.xml_parts.append(f'      <geom name="hub_geom" type="cylinder" '
                             f'size="{self.config.hub_radius} {self.config.hub_radius * 0.5}" '
                             f'material="hub_material" mass="{self.config.hub_mass}"/>')

        # Hub freejoint
        self.xml_parts.append('      <freejoint name="hub_freejoint"/>')

        # Add each segment as a simple body with hinge joint
        for i in range(num_segments):
            self._add_radial_segment(i, num_segments)

        # Close hub body
        self.xml_parts.append('    </body>')

        # Add simple ring connections (visual only)
        self._add_simple_ring(num_segments)

    def _add_radial_segment(self, index: int, num_segments: int):
        """Add a radial truss segment that reaches the elliptical edge.

        Each segment is designed to extend from the hub center to the
        elliptical reflector edge at its specific angular position.

        Args:
            index: Segment index
            num_segments: Total number of segments
        """
        angle = (2 * np.pi * index) / num_segments

        # Calculate ellipse radius at this angle
        # Ellipse equation in polar coordinates: r(θ) = ab / sqrt((b*cosθ)^2 + (a*sinθ)^2)
        a = self.config.reflector_major_axis / 2  # semi-major axis
        b = self.config.reflector_minor_axis / 2  # semi-minor axis

        cos_angle = np.cos(angle)
        sin_angle = np.sin(angle)

        # Ellipse radius at this angle (distance from center to edge)
        edge_distance = a * b / np.sqrt((b * cos_angle)**2 + (a * sin_angle)**2)

        # Segment length should reach from hub center to ellipse edge
        segment_length = edge_distance

        # Segment body (no position offset)
        segment_body_name = f"segment_{index}"
        self.xml_parts.append(f'      <body name="{segment_body_name}" pos="0 0 0">')

        # Hinge joint (rotates about Z axis)
        # This is the deployment joint that controls the segment extension
        self.xml_parts.append(f'        <joint name="{segment_body_name}_joint" type="hinge" axis="0 0 1" '
                             f'range="0.0 3.1416" stiffness="{self.config.hinge_stiffness:.4f}" '
                             f'damping="{self.config.hinge_damping:.4f}"/>')

        # Segment geom - a box representing the truss link
        # Position it at distance from hub and rotate it to point radially
        link_width = 0.02
        link_height = 0.02
        half_len = segment_length / 2

        # Geom center position: initially positioned at (half_len, 0, 0) in local frame
        # When qpos=0 (folded): geom points along +X (initial euler=0)
        # When qpos=π (deployed): geom rotates by π radians
        # To make deployed geom point outward along 'angle' direction:
        #   Initial euler should be 'angle - π' (pointing inward)
        #   After +π rotation, final euler = 'angle' (pointing outward)
        geom_pos_x = half_len
        geom_pos_y = 0.0

        # Initial rotation: points opposite to desired direction (inward/folded)
        euler_z = angle - np.pi  # Initial: pointing inward
        euler_x = 0.0
        euler_y = 0.0

        self.xml_parts.append(f'        <geom name="{segment_body_name}_geom" type="box" '
                             f'pos="{geom_pos_x:.4f} {geom_pos_y:.4f} 0" '
                             f'euler="{euler_x:.4f} {euler_y:.4f} {euler_z:.4f}" '
                             f'size="{half_len:.4f} {link_width/2:.4f} {link_height/2:.4f}" '
                             f'material="truss_material" mass="{self.config.truss_mass/num_segments:.4f}"/>')

        # Add a small sphere at the far end to visualize the connection point
        # This is in the segment's local frame, at the far end
        # When deployed, this will be at the ellipse edge
        connection_radius = 0.015  # 1.5cm radius
        self.xml_parts.append(f'        <geom name="{segment_body_name}_connection_node" type="sphere" '
                             f'pos="{segment_length:.4f} 0 0" '
                             f'size="{connection_radius:.4f}" '
                             f'material="truss_material" mass="0.01"/>')

        # Close segment body
        self.xml_parts.append('      </body>')

    def _add_simple_ring(self, num_segments: int):
        """Add simple visual ring at ellipse edge.

        Args:
            num_segments: Number of truss segments
        """
        a = self.config.reflector_major_axis / 2
        b = self.config.reflector_minor_axis / 2

        # Add thin box geoms connecting ellipse edge points
        for i in range(num_segments):
            next_i = (i + 1) % num_segments

            angle1 = (2 * np.pi * i) / num_segments
            angle2 = (2 * np.pi * next_i) / num_segments

            dist1 = a * b / np.sqrt((b * np.cos(angle1))**2 + (a * np.sin(angle1))**2)
            dist2 = a * b / np.sqrt((b * np.cos(angle2))**2 + (a * np.sin(angle2))**2)

            x1 = dist1 * np.cos(angle1)
            y1 = dist1 * np.sin(angle1)
            x2 = dist2 * np.cos(angle2)
            y2 = dist2 * np.sin(angle2)

            mid_x = (x1 + x2) / 2
            mid_y = (y1 + y2) / 2

            dx = x2 - x1
            dy = y2 - y1
            length = np.sqrt(dx**2 + dy**2)
            half_length = length / 2
            seg_angle = np.arctan2(dy, dx)

            # Add box geom in worldbody (use unique name)
            self.xml_parts.append('    <body name="ring_link_{}" pos="{} {} 0">'.format(i, mid_x, mid_y))
            self.xml_parts.append(f'      <geom name="ring_link_{i}_geom" type="box" '
                                 f'pos="0 0 0" '
                                 f'size="{half_length:.4f} 0.005 0.005" '
                                 f'euler="0 0 {seg_angle:.4f}" '
                                 f'material="truss_material" mass="0.02"/>')
            self.xml_parts.append('    </body>')

    def _add_reflector_mesh(self):
        """Add elliptical reflector mesh geom and connect to truss segments.

        The reflector mesh is attached to the truss ring at the far ends of segments.
        """
        # For now, add the mesh body as a separate body that could be connected later
        # In a full implementation, this would be connected via constraints or joints
        self.xml_parts.append('    <body name="reflector_mesh_body" pos="0 0 0.05">')
        self.xml_parts.append(f'      <geom name="reflector_mesh_geom" type="mesh" '
                             f'mesh="reflector_mesh" material="mesh_material" mass="0.1"/>')
        self.xml_parts.append('    </body>')


def create_astromesh_model(config: AstroMeshConfig) -> mujoco.MjModel:
    """Convenience function to create AstroMesh MuJoCo model.

    Args:
        config: AstroMeshConfig instance

    Returns:
        Compiled MuJoCo MjModel instance
    """
    builder = AstroMeshBuilder(config)
    return builder.build()
