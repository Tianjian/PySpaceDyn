"""
MuJoCo Simulator

This module provides the main simulation interface for MuJoCo integration,
handling simulation loops, state synchronization, and control interfaces.
"""

from typing import Optional, Callable, TYPE_CHECKING
import numpy as np

try:
    import mujoco
    MUJOCO_AVAILABLE = True
except ImportError:
    MUJOCO_AVAILABLE = False
    if TYPE_CHECKING:
        import mujoco

from ..models import ModelParameters, SpaceDynState


class MujocoSimulator:
    """
    MuJoCo simulator for space robot dynamics.
    
    This class manages MuJoCo simulation, including state synchronization
    between MuJoCo and PySpaceDyn formats, control input handling, and
    sensor data access.
    """
    
    def __init__(
        self,
        model,
        data=None
    ):
        """
        Initialize the simulator.
        
        Args:
            model: MuJoCo MjModel instance
            data: Optional MuJoCo MjData instance (created from model if None)
        """
        if not MUJOCO_AVAILABLE:
            raise ImportError(
                "MuJoCo is not installed. Install it with: pip install mujoco"
            )
        
        self.model = model
        self.data = data if data is not None else mujoco.MjData(model)
        
        # Control function callback
        self.control_callback: Optional[Callable] = None
        
        # Simulation time
        self.time = 0.0
        
    def reset(self, initial_state: Optional[SpaceDynState] = None):
        """
        Reset the simulation to initial conditions.
        
        Args:
            initial_state: Optional initial state (uses zeros if None)
        """
        mujoco.mj_reset(self.model, self.data)
        self.time = 0.0
        
        if initial_state is not None:
            self._set_state_from_spacedyn(initial_state)
    
    def step(
        self,
        control_input: Optional[np.ndarray] = None,
        n_steps: int = 1
    ) -> float:
        """
        Advance simulation by one or more steps.
        
        Args:
            control_input: Optional control torque/force vector
            n_steps: Number of physics steps to take
            
        Returns:
            Current simulation time
        """
        # Apply control input if provided
        if control_input is not None:
            self._apply_control(control_input)
        elif self.control_callback is not None:
            control_input = self.control_callback(self.get_state())
            self._apply_control(control_input)
        
        # Step simulation
        for _ in range(n_steps):
            mujoco.mj_step(self.model, self.data)
            self.time = self.data.time
        
        return self.time
    
    def set_control_callback(self, callback: Callable):
        """
        Set a control callback function.
        
        Args:
            callback: Function that takes current state and returns control input
        """
        self.control_callback = callback
    
    def _apply_control(self, control_input: np.ndarray):
        """
        Apply control input to actuators.
        
        Args:
            control_input: Control torque/force vector
        """
        n_actuators = min(len(control_input), self.model.nu)
        self.data.ctrl[:n_actuators] = control_input[:n_actuators]
    
    def get_state(self) -> SpaceDynState:
        """
        Get current simulation state as SpaceDynState.
        
        Returns:
            Current state in PySpaceDyn format
        """
        state = SpaceDynState()
        state.initialize(self.model.nbody - 1, self.model.njnt)
        
        # Get base position and orientation
        state.base_position = self.data.qpos[:3].copy()
        state.base_velocity = self.data.qvel[:3].copy()
        
        # Get base orientation (quaternion)
        state.base_quaternion = self.data.qpos[3:7].copy()
        state.base_angular_velocity = self.data.qvel[3:6].copy()
        
        # Get joint states
        if self.model.njnt > 0:
            state.joint_angles = self.data.qpos[7:7+self.model.njnt].copy()
            state.joint_velocities = self.data.qvel[6:6+self.model.njnt].copy()
        
        return state
    
    def set_state(self, state: SpaceDynState):
        """
        Set simulation state from SpaceDynState.
        
        Args:
            state: State in PySpaceDyn format
        """
        # Set base position and orientation
        self.data.qpos[:3] = state.base_position
        self.data.qpos[3:7] = state.base_quaternion
        
        # Set base velocity
        self.data.qvel[:3] = state.base_velocity
        self.data.qvel[3:6] = state.base_angular_velocity
        
        # Set joint states
        if self.model.njnt > 0 and state.joint_angles is not None:
            self.data.qpos[7:7+self.model.njnt] = state.joint_angles
        if self.model.njnt > 0 and state.joint_velocities is not None:
            self.data.qvel[6:6+self.model.njnt] = state.joint_velocities
    
    def _set_state_from_spacedyn(self, state: SpaceDynState):
        """Alias for set_state."""
        self.set_state(state)
    
    def get_sensor_data(self, sensor_name: str) -> np.ndarray:
        """
        Read data from a named sensor.
        
        Args:
            sensor_name: Name of the sensor
            
        Returns:
            Sensor data array
        """
        sensor_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name
        )
        if sensor_id == -1:
            raise ValueError(f"Sensor '{sensor_name}' not found")
        
        # Extract sensor data based on type
        sensor_adr = self.model.sensor_adr[sensor_id]
        sensor_dim = self.model.sensor_dim[sensor_id]
        
        return self.data.sensordata[sensor_adr:sensor_adr + sensor_dim].copy()
    
    def get_all_sensor_data(self) -> dict:
        """
        Get data from all sensors.
        
        Returns:
            Dictionary mapping sensor names to data arrays
        """
        sensors = {}
        for i in range(self.model.nsensor):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, i)
            if name:
                sensors[name] = self.get_sensor_data(name)
        return sensors
    
    def get_joint_positions(self) -> np.ndarray:
        """
        Get current joint positions.
        
        Returns:
            Array of joint positions
        """
        if self.model.njnt == 0:
            return np.array([])
        return self.data.qpos[7:7+self.model.njnt].copy()
    
    def get_joint_velocities(self) -> np.ndarray:
        """
        Get current joint velocities.
        
        Returns:
            Array of joint velocities
        """
        if self.model.njnt == 0:
            return np.array([])
        return self.data.qvel[6:6+self.model.njnt].copy()
    
    def get_base_position(self) -> np.ndarray:
        """
        Get base body position.
        
        Returns:
            Position vector [x, y, z]
        """
        return self.data.qpos[:3].copy()
    
    def get_base_orientation(self) -> np.ndarray:
        """
        Get base body orientation as quaternion.
        
        Returns:
            Quaternion [w, x, y, z]
        """
        return self.data.qpos[3:7].copy()
    
    def get_base_velocity(self) -> np.ndarray:
        """
        Get base body linear velocity.
        
        Returns:
            Linear velocity vector [vx, vy, vz]
        """
        return self.data.qvel[:3].copy()
    
    def get_base_angular_velocity(self) -> np.ndarray:
        """
        Get base body angular velocity.
        
        Returns:
            Angular velocity vector [wx, wy, wz]
        """
        return self.data.qvel[3:6].copy()
    
    def render(self):
        """
        Render the current state (if viewer is available).
        """
        if hasattr(self, 'viewer'):
            self.viewer.sync()
        else:
            print("No viewer attached. Use attach_viewer() first.")
    
    def attach_viewer(self, renderer: str = 'glfw'):
        """
        Attach a renderer for visualization.
        
        Args:
            renderer: Renderer type ('glfw' or 'offscreen')
        """
        try:
            if renderer == 'glfw':
                from mujoco import viewer
                self.viewer = viewer.launch_passive(
                    self.model, self.data
                )
            elif renderer == 'offscreen':
                from mujoco import renderer
                self.renderer = renderer.Renderer(self.model, self.data)
        except ImportError:
            print("MuJoCo viewer not available. Install with: pip install mujoco-renderer")
    
    def close(self):
        """Close the viewer if attached."""
        if hasattr(self, 'viewer'):
            self.viewer.close()
        if hasattr(self, 'renderer'):
            self.renderer.close()
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
