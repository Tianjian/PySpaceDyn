"""
MuJoCo XML Model Builder

This module provides functionality to build MuJoCo XML models from
PySpaceDyn ModelParameters, enabling automatic conversion of space robot
models to MuJoCo format for high-fidelity physics simulation.
"""

from typing import Optional, Tuple, TYPE_CHECKING
import numpy as np

try:
    import mujoco
    MUJOCO_AVAILABLE = True
except ImportError:
    MUJOCO_AVAILABLE = False
    if TYPE_CHECKING:
        import mujoco

from ..models import ModelParameters


class MujocoModelBuilder:
    """
    Builder for creating MuJoCo XML models from PySpaceDyn ModelParameters.
    
    This class provides methods to construct MuJoCo XML files that represent
    space robots with proper physics properties, sensors, and actuators.
    """
    
    def __init__(self, model_params: ModelParameters):
        """
        Initialize the builder with model parameters.
        
        Args:
            model_params: PySpaceDyn ModelParameters describing the robot
        """
        if not MUJOCO_AVAILABLE:
            raise ImportError(
                "MuJoCo is not installed. Install it with: pip install mujoco"
            )
        
        self.model_params = model_params
        self.xml_parts = []
        
    def build(self):
        """
        Build and compile the MuJoCo model from ModelParameters.
        
        Returns:
            Compiled MuJoCo MjModel instance
        """
        # Build XML string
        xml_str = self._build_xml()
        
        # Compile MuJoCo model
        model = mujoco.MjModel.from_xml_string(xml_str)
        
        return model
    
    def _build_xml(self) -> str:
        """
        Build complete MuJoCo XML string.
        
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
        
        # Assets (materials, textures)
        self._add_assets()
        
        # Default settings
        self._add_defaults()
        
        # World body
        self._add_world()
        
        # Close tag
        self._close_mujoco()
        
        return '\n'.join(self.xml_parts)
    
    def _add_header(self):
        """Add XML header and opening mujoco tag."""
        self.xml_parts.append('<?xml version="1.0" encoding="UTF-8"?>')
        self.xml_parts.append('<mujoco>')
    
    def _add_compiler(self):
        """Add compiler options."""
        self.xml_parts.append('  <compiler angle="radian" meshdir="meshes" texturedir="textures">')
        self.xml_parts.append('  </compiler>')
    
    def _add_options(self):
        """Add simulation options."""
        self.xml_parts.append('  <option>')
        self.xml_parts.append('    <flag timestep="0" density="0"/>')
        self.xml_parts.append('    <flag gravity="0" />')  # Space environment, no gravity
        self.xml_parts.append('  </option>')
    
    def _add_assets(self):
        """Add materials and textures."""
        self.xml_parts.append('  <asset>')
        self.xml_parts.append('    <material name="body_mat" rgba="0.3 0.5 0.8 1"/>')
        self.xml_parts.append('    <material name="link_mat" rgba="0.6 0.6 0.6 1"/>')
        self.xml_parts.append('    <material name="joint_mat" rgba="0.8 0.3 0.3 1"/>')
        self.xml_parts.append('  </asset>')
    
    def _add_defaults(self):
        """Add default settings for bodies and joints."""
        self.xml_parts.append('  <default>')
        self.xml_parts.append('    <geom material="link_mat" friction="0.5 0.5 0.1"/>')
        self.xml_parts.append('    <joint limited="true" damping="0.01" armature="0.01"/>')
        self.xml_parts.append('  </default>')
    
    def _add_world(self):
        """Add world body and robot structure."""
        self.xml_parts.append('  <worldbody>')
        
        # Add base body (floating base)
        self._add_base_body()
        
        # Add links
        for i in range(self.model_params.num_links):
            self._add_link_body(i)
        
        self.xml_parts.append('  </worldbody>')
    
    def _add_base_body(self):
        """Add the floating base body."""
        lp = self.model_params
        
        self.xml_parts.append('    <body name="base" pos="0 0 0">')
        
        # Add free joint for 6-DOF floating base
        self.xml_parts.append('      <freejoint/>')
        
        # Add base geometry
        if lp.base_mass > 0:
            self.xml_parts.append(
                f'      <geom name="base_geom" type="box" '
                f'size="{0.1} {0.1} {0.1}" mass="{lp.base_mass}" '
                f'material="body_mat"/>'
            )
        
        # Add reference frames for links
        for i in range(lp.num_links):
            self.xml_parts.append(
                f'      <body name="link{i}_parent" pos="{lp.link_params[i].position[0]} '
                f'{lp.link_params[i].position[1]} {lp.link_params[i].position[2]}">'
            )
            self.xml_parts.append(f'      </body>')
        
        self.xml_parts.append('    </body>')
    
    def _add_link_body(self, link_idx: int):
        """Add a link body to the model."""
        lp = self.model_params
        link = lp.link_params[link_idx]
        
        # Skip if this link is already added in base
        if link_idx < lp.num_links and link.joint_type != 'fixed':
            # Add joint
            if link.joint_type == 'revolute':
                self.xml_parts.append(
                    f'      <joint name="joint_{link_idx}" type="hinge" '
                    f'axis="{link.joint_axis[0]} {link.joint_axis[1]} {link.joint_axis[2]}" '
                    f'range="{link.joint_limits[0]} {link.joint_limits[1]}"/>'
                )
            elif link.joint_type == 'prismatic':
                self.xml_parts.append(
                    f'      <joint name="joint_{link_idx}" type="slide" '
                    f'axis="{link.joint_axis[0]} {link.joint_axis[1]} {link.joint_axis[2]}"/>'
                )
            
            # Add geometry
            if link.geometry_type == 'box':
                size_str = ' '.join([str(s/2) for s in link.geometry_size])
                self.xml_parts.append(
                    f'      <geom name="link_{link_idx}_geom" type="box" '
                    f'size="{size_str}" mass="{link.mass}" material="link_mat"/>'
                )
            elif link.geometry_type == 'cylinder':
                radius = link.geometry_size[0]
                height = link.geometry_size[1]
                self.xml_parts.append(
                    f'      <geom name="link_{link_idx}_geom" type="cylinder" '
                    f'size="{radius} {height/2}" mass="{link.mass}" material="link_mat"/>'
                )
            elif link.geometry_type == 'sphere':
                radius = link.geometry_size[0]
                self.xml_parts.append(
                    f'      <geom name="link_{link_idx}_geom" type="sphere" '
                    f'size="{radius}" mass="{link.mass}" material="link_mat"/>'
                )
    
    def _close_mujoco(self):
        """Close the mujoco XML tag."""
        self.xml_parts.append('</mujoco>')
    
    def add_actuator(self, actuator_type: str, joint_idx: int, params: dict):
        """
        Add an actuator to the model.
        
        Args:
            actuator_type: Type of actuator ('motor', 'velocity', 'position')
            joint_idx: Index of joint to actuate
            params: Actuator parameters
        """
        if not hasattr(self, 'actuators'):
            self.actuators = []
        
        self.actuators.append({
            'type': actuator_type,
            'joint': joint_idx,
            'params': params
        })
    
    def add_sensor(self, sensor_type: str, params: dict):
        """
        Add a sensor to the model.
        
        Args:
            sensor_type: Type of sensor ('touch', 'accelerometer', 'gyro', etc.)
            params: Sensor parameters
        """
        if not hasattr(self, 'sensors'):
            self.sensors = []
        
        self.sensors.append({
            'type': sensor_type,
            'params': params
        })
    
    def save_xml(self, filepath: str):
        """
        Save the generated XML to a file.
        
        Args:
            filepath: Path to save the XML file
        """
        xml_str = self._build_xml()
        with open(filepath, 'w') as f:
            f.write(xml_str)


def create_mujoco_model_from_parameters(
    model_params: ModelParameters,
    verbose: bool = False
) -> Tuple:
    """
    Convenience function to create MuJoCo model and data from parameters.
    
    Args:
        model_params: PySpaceDyn ModelParameters
        verbose: If True, print model information
        
    Returns:
        Tuple of (MjModel, MjData)
    """
    builder = MujocoModelBuilder(model_params)
    model = builder.build()
    data = mujoco.MjData(model)
    
    if verbose:
        print(f"MuJoCo model created:")
        print(f"  - Bodies: {model.nbody}")
        print(f"  - Joints: {model.njnt}")
        print(f"  - DOFs: {model.nv}")
        print(f"  - Geoms: {model.ngeom}")
    
    return model, data
