"""
Actuator Models for Space Robots

This module provides actuator models commonly used in space robotics,
including reaction wheels, thrusters, and magnetic torquers.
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


class ActuatorBase:
    """Base class for actuators."""
    
    def __init__(self, name: str):
        """
        Initialize actuator.
        
        Args:
            name: Actuator name
        """
        self.name = name
    
    def compute_command(self, *args, **kwargs) -> np.ndarray:
        """
        Compute actuator command.
        
        Returns:
            Command array
        """
        raise NotImplementedError("Subclasses must implement compute_command")


class ReactionWheel(ActuatorBase):
    """
    Reaction wheel actuator for attitude control.
    
    Uses angular momentum exchange to generate control torques.
    """
    
    def __init__(
        self,
        name: str,
        max_torque: float = 0.1,
        max_speed: float = 6000.0,
        moment_of_inertia: float = 0.001,
        friction: float = 0.0001
    ):
        """
        Initialize reaction wheel.
        
        Args:
            name: Actuator name
            max_torque: Maximum output torque (Nm)
            max_speed: Maximum wheel speed (rad/s)
            moment_of_inertia: Wheel moment of inertia (kg·m²)
            friction: Friction coefficient
        """
        super().__init__(name)
        self.max_torque = max_torque
        self.max_speed = max_speed
        self.I = moment_of_inertia
        self.friction = friction
        
        # State
        self.angular_velocity = 0.0
        self.angular_momentum = 0.0
    
    def update(self, command: float, dt: float):
        """
        Update reaction wheel state.
        
        Args:
            command: Commanded torque (Nm)
            dt: Time step (s)
        """
        # Limit command
        command = np.clip(command, -self.max_torque, self.max_torque)
        
        # Apply friction
        friction_torque = -self.friction * self.angular_velocity
        
        # Update angular velocity
        alpha = (command + friction_torque) / self.I
        self.angular_velocity += alpha * dt
        
        # Limit speed
        self.angular_velocity = np.clip(
            self.angular_velocity, -self.max_speed, self.max_speed
        )
        
        # Update momentum
        self.angular_momentum = self.I * self.angular_velocity
    
    def get_torque(self) -> float:
        """
        Get current reaction torque on spacecraft.
        
        Returns:
            Reaction torque (Nm)
        """
        return -self.I * (self.friction * self.angular_velocity) / self.I
    
    def get_momentum(self) -> float:
        """
        Get current angular momentum.
        
        Returns:
            Angular momentum (kg·m²/s)
        """
        return self.angular_momentum
    
    def saturate(self, momentum_limit: float) -> float:
        """
        Compute desaturation torque needed.
        
        Args:
            momentum_limit: Maximum allowable momentum
            
        Returns:
            Desaturation torque (Nm)
        """
        if abs(self.angular_momentum) > momentum_limit:
            # Return torque to reduce momentum
            direction = np.sign(self.angular_momentum)
            return -direction * self.max_torque
        return 0.0
    
    def add_to_mujoco(
        self,
        model,
        body_name: str,
        axis: np.ndarray = np.array([0, 0, 1]),
        gear_ratio: float = 1.0
    ):
        """
        Add reaction wheel actuator to MuJoCo model.
        
        Args:
            model: MuJoCo model
            body_name: Name of body to attach actuator to
            axis: Rotation axis of the wheel
            gear_ratio: Gear ratio
        """
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id == -1:
            raise ValueError(f"Body '{body_name}' not found")
        
        # Add actuator
        actuator = mujoco.MjSpec().add_actuator()
        actuator.gear = np.append(axis * gear_ratio, 0)
        actuator.jntid = body_id
        actuator.name = self.name


class Thruster(ActuatorBase):
    """
    Thruster actuator for translational and attitude control.
    
    Generates force by expelling propellant.
    """
    
    def __init__(
        self,
        name: str,
        max_force: float = 10.0,
        position: np.ndarray = np.array([0.5, 0, 0]),
        direction: np.ndarray = np.array([1, 0, 0]),
        specific_impulse: float = 300.0,
        efficiency: float = 0.95
    ):
        """
        Initialize thruster.
        
        Args:
            name: Actuator name
            max_force: Maximum thrust force (N)
            position: Thruster position relative to COM (m)
            direction: Thrust direction in body frame
            specific_impulse: Specific impulse (s)
            efficiency: Thruster efficiency
        """
        super().__init__(name)
        self.max_force = max_force
        self.position = np.array(position)
        self.direction = np.array(direction) / np.linalg.norm(direction)
        self.isp = specific_impulse
        self.efficiency = efficiency
        
        # State
        self.current_thrust = 0.0
        self.fuel_mass = 1.0  # kg (starting fuel)
        self.total_impulse = 0.0
    
    def update(self, command: float, dt: float):
        """
        Update thruster state.
        
        Args:
            command: Commanded throttle (0 to 1)
            dt: Time step (s)
        """
        # Limit command
        throttle = np.clip(command, 0.0, 1.0)
        
        # Compute thrust
        self.current_thrust = throttle * self.max_force * self.efficiency
        
        # Compute fuel consumption
        if self.current_thrust > 0:
            mass_flow_rate = self.current_thrust / (self.isp * 9.81)
            fuel_consumed = mass_flow_rate * dt
            
            if self.fuel_mass >= fuel_consumed:
                self.fuel_mass -= fuel_consumed
                self.total_impulse += self.current_thrust * dt
            else:
                # Out of fuel
                fuel_consumed = self.fuel_mass
                self.fuel_mass = 0.0
                self.current_thrust = fuel_consumed / (mass_flow_rate * dt) * self.current_thrust
    
    def get_force(self) -> np.ndarray:
        """
        Get current force vector in body frame.
        
        Returns:
            Force vector [Fx, Fy, Fz] (N)
        """
        return self.direction * self.current_thrust
    
    def get_torque(self) -> np.ndarray:
        """
        Get current torque vector about COM.
        
        Returns:
            Torque vector [Tx, Ty, Tz] (Nm)
        """
        return np.cross(self.position, self.get_force())
    
    def get_fuel_remaining(self) -> float:
        """
        Get remaining fuel mass.
        
        Returns:
            Fuel mass (kg)
        """
        return self.fuel_mass
    
    def add_to_mujoco(
        self,
        model,
        body_name: str,
        site_name: Optional[str] = None
    ):
        """
        Add thruster actuator to MuJoCo model.
        
        Args:
            model: MuJoCo model
            body_name: Name of body to attach actuator to
            site_name: Optional site name for force application point
        """
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id == -1:
            raise ValueError(f"Body '{body_name}' not found")
        
        # Add actuator
        actuator = mujoco.MjSpec().add_actuator()
        actuator.gear = self.direction * self.max_force
        actuator.jntid = body_id
        actuator.name = self.name


class MagneticTorquer(ActuatorBase):
    """
    Magnetic torquer (magnetorquer) for attitude control.
    
    Generates torque by interacting with Earth's magnetic field.
    """
    
    def __init__(
        self,
        name: str,
        max_magnetic_moment: float = 10.0,
        area: float = 0.1,
        turns: int = 1000
    ):
        """
        Initialize magnetic torquer.
        
        Args:
            name: Actuator name
            max_magnetic_moment: Maximum magnetic moment (Am²)
            area: Coil cross-sectional area (m²)
            turns: Number of turns in coil
        """
        super().__init__(name)
        self.max_moment = max_magnetic_moment
        self.area = area
        self.turns = turns
        
        # State
        self.current_magnetic_moment = np.zeros(3)
        self.current = 0.0
    
    def update(
        self,
        command: np.ndarray,
        magnetic_field: np.ndarray
    ):
        """
        Update magnetic torquer state.
        
        Args:
            command: Commanded magnetic moment [mx, my, mz] (Am²)
            magnetic_field: Earth's magnetic field vector [Bx, By, Bz] (µT)
        """
        # Limit command
        moment_magnitude = np.linalg.norm(command)
        if moment_magnitude > self.max_moment:
            command = command / moment_magnitude * self.max_moment
        
        self.current_magnetic_moment = command
        
        # Compute current
        self.current = moment_magnitude / (self.turns * self.area)
    
    def get_torque(self, magnetic_field: np.ndarray) -> np.ndarray:
        """
        Get current torque from magnetic field interaction.
        
        Args:
            magnetic_field: Earth's magnetic field vector [Bx, By, Bz] (T)
            
        Returns:
            Torque vector [Tx, Ty, Tz] (Nm)
        """
        # Convert µT to T
        B = magnetic_field * 1e-6
        
        # Torque = m × B
        torque = np.cross(self.current_magnetic_moment, B)
        
        return torque
    
    def get_magnetic_moment(self) -> np.ndarray:
        """
        Get current magnetic moment.
        
        Returns:
            Magnetic moment vector [mx, my, mz] (Am²)
        """
        return self.current_magnetic_moment
    
    def get_current(self) -> float:
        """
        Get current through coil.
        
        Returns:
            Current (A)
        """
        return self.current
    
    def compute_command(
        self,
        desired_torque: np.ndarray,
        magnetic_field: np.ndarray
    ) -> np.ndarray:
        """
        Compute magnetic moment needed to produce desired torque.
        
        Args:
            desired_torque: Desired torque vector [Tx, Ty, Tz] (Nm)
            magnetic_field: Earth's magnetic field vector [Bx, By, Bz] (T)
            
        Returns:
            Required magnetic moment vector [mx, my, mz] (Am²)
        """
        # Convert µT to T
        B = magnetic_field * 1e-6
        
        # Solve m × B = τ
        # Use pseudoinverse for underdetermined system
        B_cross = np.array([
            [0, -B[2], B[1]],
            [B[2], 0, -B[0]],
            [-B[1], B[0], 0]
        ])
        
        # Least squares solution
        m = np.linalg.lstsq(B_cross, desired_torque, rcond=None)[0]
        
        # Limit to max moment
        m_magnitude = np.linalg.norm(m)
        if m_magnitude > self.max_moment:
            m = m / m_magnitude * self.max_moment
        
        return m


class ControlMomentGyroscope(ActuatorBase):
    """
    Control Moment Gyroscope (CMG) for attitude control.
    
    Uses gimbaled spinning rotor for large torque output.
    """
    
    def __init__(
        self,
        name: str,
        wheel_speed: float = 6000.0,
        wheel_inertia: float = 0.01,
        gimbal_inertia: float = 0.001,
        max_gimbal_rate: float = 5.0
    ):
        """
        Initialize CMG.
        
        Args:
            name: Actuator name
            wheel_speed: Rotor spin rate (rad/s)
            wheel_inertia: Rotor moment of inertia (kg·m²)
            gimbal_inertia: Gimbal moment of inertia (kg·m²)
            max_gimbal_rate: Maximum gimbal rate (rad/s)
        """
        super().__init__(name)
        self.wheel_speed = wheel_speed
        self.h = wheel_inertia * wheel_speed  # Angular momentum
        self.I_wheel = wheel_inertia
        self.I_gimbal = gimbal_inertia
        self.max_gimbal_rate = max_gimbal_rate
        
        # State
        self.gimbal_angle = 0.0
        self.gimbal_rate = 0.0
        self.singularity = False
    
    def update(self, command: float, dt: float):
        """
        Update CMG state.
        
        Args:
            command: Commanded gimbal rate (rad/s)
            dt: Time step (s)
        """
        # Limit command
        command = np.clip(command, -self.max_gimbal_rate, self.max_gimbal_rate)
        
        # Update gimbal angle
        self.gimbal_angle += command * dt
        
        # Check for singularity (when output torque approaches zero)
        # Singularity occurs when gimbal angle reaches 90 degrees
        if abs(np.sin(self.gimbal_angle)) < 0.01:
            self.singularity = True
        else:
            self.singularity = False
    
    def get_torque(self) -> float:
        """
        Get current output torque.
        
        Returns:
            Output torque (Nm)
        """
        # Output torque = h * omega_gimbal * cos(gimbal_angle)
        torque = self.h * self.gimbal_rate * np.cos(self.gimbal_angle)
        return torque
    
    def get_momentum(self) -> float:
        """
        Get angular momentum of rotor.
        
        Returns:
            Angular momentum (kg·m²/s)
        """
        return self.h
    
    def is_singular(self) -> bool:
        """
        Check if CMG is in singularity.
        
        Returns:
            True if singular, False otherwise
        """
        return self.singularity
    
    def escape_singularity(self):
        """Apply singularity escape maneuver."""
        # Move gimbal slightly away from singular configuration
        if self.singularity:
            self.gimbal_angle += np.sign(self.gimbal_angle) * 0.1
            self.singularity = False
