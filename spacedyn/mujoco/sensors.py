"""
Sensor Models for Space Robots

This module provides sensor models commonly used in space robotics,
including gyroscopes, star sensors, and accelerometers.
"""

from typing import Optional, TYPE_CHECKING
import numpy as np

try:
    import mujoco
    MUJOCO_AVAILABLE = True
except ImportError:
    MUJOCO_AVAILABLE = False
    if TYPE_CHECKING:
        import mujoco


class SensorBase:
    """Base class for sensors."""
    
    def __init__(self, name: str, noise_std: float = 0.0):
        """
        Initialize sensor.
        
        Args:
            name: Sensor name
            noise_std: Standard deviation of measurement noise
        """
        self.name = name
        self.noise_std = noise_std
    
    def _add_noise(self, measurement: np.ndarray) -> np.ndarray:
        """
        Add Gaussian noise to measurement.
        
        Args:
            measurement: Clean measurement
            
        Returns:
            Noisy measurement
        """
        if self.noise_std > 0:
            noise = np.random.randn(*measurement.shape) * self.noise_std
            return measurement + noise
        return measurement


class Gyroscope(SensorBase):
    """
    Gyroscope sensor for measuring angular velocity.
    
    Measures angular velocity of the body frame relative to the inertial frame,
    expressed in the body frame.
    """
    
    def __init__(
        self,
        name: str,
        noise_std: float = 0.01,
        bias: Optional[np.ndarray] = None
    ):
        """
        Initialize gyroscope.
        
        Args:
            name: Sensor name
            noise_std: Standard deviation of angular velocity noise (rad/s)
            bias: Bias vector [wx, wy, wz] (rad/s)
        """
        super().__init__(name, noise_std)
        self.bias = bias if bias is not None else np.zeros(3)
    
    def measure(
        self,
        angular_velocity: np.ndarray,
        orientation: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Measure angular velocity.
        
        Args:
            angular_velocity: Angular velocity in inertial frame [wx, wy, wz]
            orientation: Body quaternion (for frame transformation)
            
        Returns:
            Measured angular velocity in body frame
        """
        # If orientation is provided, transform to body frame
        if orientation is not None:
            # Convert quaternion to rotation matrix
            w, x, y, z = orientation
            R = np.array([
                [1 - 2*y**2 - 2*z**2, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
                [2*x*y + 2*z*w, 1 - 2*x**2 - 2*z**2, 2*y*z - 2*x*w],
                [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x**2 - 2*y**2]
            ])
            # Transform to body frame
            omega_body = R.T @ angular_velocity
        else:
            omega_body = angular_velocity
        
        # Add bias and noise
        measurement = omega_body + self.bias
        measurement = self._add_noise(measurement)
        
        return measurement
    
    def add_to_mujoco(
        self,
        model,
        body_name: str,
        pos: np.ndarray = np.array([0, 0, 0])
    ):
        """
        Add gyroscope sensor to MuJoCo model.
        
        Args:
            model: MuJoCo model
            body_name: Name of body to attach sensor to
            pos: Sensor position relative to body
        """
        # Find body index
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id == -1:
            raise ValueError(f"Body '{body_name}' not found")
        
        # Add gyro sensor
        sensor = mujoco.MjSpec().add_sensor()
        sensor.type = mujoco.mjtSensor.mjSENS_GYRO
        sensor.objtype = mujoco.mjtObj.mjOBJ_BODY
        sensor.objid = body_id
        sensor.name = self.name
        sensor.noise = self.noise_std ** 2


class StarSensor(SensorBase):
    """
    Star sensor for attitude determination.
    
    Measures orientation relative to inertial frame by detecting star patterns.
    Provides quaternion orientation measurement.
    """
    
    def __init__(
        self,
        name: str,
        noise_std: float = 0.001,
        field_of_view: float = 60.0,
        num_stars: int = 10
    ):
        """
        Initialize star sensor.
        
        Args:
            name: Sensor name
            noise_std: Standard deviation of orientation noise (rad)
            field_of_view: Field of view in degrees
            num_stars: Number of stars tracked
        """
        super().__init__(name, noise_std)
        self.field_of_view = np.radians(field_of_view)
        self.num_stars = num_stars
    
    def measure(
        self,
        quaternion: np.ndarray
    ) -> np.ndarray:
        """
        Measure orientation (quaternion).
        
        Args:
            quaternion: True quaternion [w, x, y, z]
            
        Returns:
            Measured quaternion with noise
        """
        # Normalize quaternion
        quaternion = quaternion / np.linalg.norm(quaternion)
        
        # Add small noise to quaternion components (excluding w for normalization)
        noise = np.random.randn(4) * self.noise_std
        noisy_quat = quaternion + noise
        noisy_quat = noisy_quat / np.linalg.norm(noisy_quat)
        
        return noisy_quat
    
    def measure_euler(
        self,
        quaternion: np.ndarray
    ) -> np.ndarray:
        """
        Measure orientation as Euler angles (roll, pitch, yaw).
        
        Args:
            quaternion: True quaternion [w, x, y, z]
            
        Returns:
            Measured Euler angles [roll, pitch, yaw] in radians
        """
        # Convert quaternion to Euler angles
        w, x, y, z = quaternion
        
        # Roll (x-axis rotation)
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = np.arctan2(sinr_cosp, cosr_cosp)
        
        # Pitch (y-axis rotation)
        sinp = 2 * (w * y - z * x)
        if abs(sinp) >= 1:
            pitch = np.copysign(np.pi / 2, sinp)
        else:
            pitch = np.arcsin(sinp)
        
        # Yaw (z-axis rotation)
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        yaw = np.arctan2(siny_cosp, cosy_cosp)
        
        euler = np.array([roll, pitch, yaw])
        
        # Add noise
        euler = self._add_noise(euler)
        
        return euler


class Accelerometer(SensorBase):
    """
    Accelerometer sensor for measuring linear acceleration.
    
    Measures proper acceleration (including gravity if enabled) in the body frame.
    """
    
    def __init__(
        self,
        name: str,
        noise_std: float = 0.01,
        bias: Optional[np.ndarray] = None
    ):
        """
        Initialize accelerometer.
        
        Args:
            name: Sensor name
            noise_std: Standard deviation of acceleration noise (m/s²)
            bias: Bias vector [ax, ay, az] (m/s²)
        """
        super().__init__(name, noise_std)
        self.bias = bias if bias is not None else np.zeros(3)
    
    def measure(
        self,
        acceleration: np.ndarray,
        orientation: Optional[np.ndarray] = None,
        gravity: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Measure acceleration.
        
        Args:
            acceleration: Linear acceleration in inertial frame [ax, ay, az]
            orientation: Body quaternion (for frame transformation)
            gravity: Gravity vector in inertial frame (optional)
            
        Returns:
            Measured acceleration in body frame
        """
        # Add gravity if provided
        if gravity is not None:
            acceleration = acceleration + gravity
        
        # Transform to body frame if orientation is provided
        if orientation is not None:
            w, x, y, z = orientation
            R = np.array([
                [1 - 2*y**2 - 2*z**2, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
                [2*x*y + 2*z*w, 1 - 2*x**2 - 2*z**2, 2*y*z - 2*x*w],
                [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x**2 - 2*y**2]
            ])
            accel_body = R.T @ acceleration
        else:
            accel_body = acceleration
        
        # Add bias and noise
        measurement = accel_body + self.bias
        measurement = self._add_noise(measurement)
        
        return measurement


class Magnetometer(SensorBase):
    """
    Magnetometer for measuring magnetic field.
    
    Measures the Earth's magnetic field vector in the body frame,
    used for attitude determination and navigation.
    """
    
    def __init__(
        self,
        name: str,
        noise_std: float = 0.1,
        magnetic_declination: float = 0.0,
        magnetic_inclination: float = 0.0
    ):
        """
        Initialize magnetometer.
        
        Args:
            name: Sensor name
            noise_std: Standard deviation of magnetic field noise (µT)
            magnetic_declination: Magnetic declination angle (radians)
            magnetic_inclination: Magnetic inclination angle (radians)
        """
        super().__init__(name, noise_std)
        self.declination = magnetic_declination
        self.inclination = magnetic_inclination
        
        # Earth's magnetic field magnitude (approximate)
        self.field_magnitude = 50.0  # µT
        
    def measure(
        self,
        position: np.ndarray,
        orientation: np.ndarray
    ) -> np.ndarray:
        """
        Measure magnetic field vector in body frame.
        
        Args:
            position: Position in ECEF frame (km)
            orientation: Body quaternion
            
        Returns:
            Measured magnetic field in body frame (µT)
        """
        # Compute Earth's magnetic field in inertial frame
        # Simplified model (dipole approximation)
        lat = np.arctan2(position[2], np.sqrt(position[0]**2 + position[1]**2))
        lon = np.arctan2(position[1], position[0])
        
        # Magnetic field components in NED frame
        B_north = -self.field_magnitude * np.cos(lat - self.inclination)
        B_east = 0
        B_down = -self.field_magnitude * np.sin(lat - self.inclination) * 2
        
        # Rotate by declination
        B_inertial = np.array([
            B_north * np.cos(self.declination) - B_east * np.sin(self.declination),
            B_north * np.sin(self.declination) + B_east * np.cos(self.declination),
            B_down
        ])
        
        # Transform to body frame
        w, x, y, z = orientation
        R = np.array([
            [1 - 2*y**2 - 2*z**2, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
            [2*x*y + 2*z*w, 1 - 2*x**2 - 2*z**2, 2*y*z - 2*x*w],
            [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x**2 - 2*y**2]
        ])
        B_body = R.T @ B_inertial
        
        # Add noise
        B_body = self._add_noise(B_body)
        
        return B_body
