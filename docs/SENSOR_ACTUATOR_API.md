# Sensor and Actuator API Reference

This document provides detailed API documentation for sensor and actuator models in PySpaceDyn.

## Table of Contents

- [Sensors](#sensors)
  - [Gyroscope](#gyroscope)
  - [StarSensor](#starsensor)
  - [Accelerometer](#accelerometer)
  - [Magnetometer](#magnetometer)
- [Actuators](#actuators)
  - [ReactionWheel](#reactionwheel)
  - [Thruster](#thruster)
  - [MagneticTorquer](#magnetictorquer)
  - [ControlMomentGyroscope](#controlmomentgyroscope)

---

## Sensors

### Gyroscope

Measures angular velocity in the body frame.

#### Constructor

```python
Gyroscope(
    name: str,
    noise_std: float = 0.01,
    bias: Optional[np.ndarray] = None
)
```

**Parameters:**
- `name` (str): Sensor name
- `noise_std` (float): Standard deviation of angular velocity noise in rad/s. Default: 0.01
- `bias` (Optional[np.ndarray]): Bias vector [wx, wy, wz] in rad/s. Default: zeros(3)

#### Methods

##### `measure(angular_velocity, orientation) -> np.ndarray`

Measure angular velocity with noise and bias.

**Parameters:**
- `angular_velocity` (np.ndarray): Angular velocity in inertial frame [wx, wy, wz] rad/s
- `orientation` (Optional[np.ndarray]): Body quaternion for frame transformation [qw, qx, qy, qz]

**Returns:**
- `np.ndarray`: Measured angular velocity in body frame [wx, wy, wz] rad/s

**Example:**
```python
from spacedyn.mujoco import Gyroscope
import numpy as np

gyro = Gyroscope("gyro", noise_std=0.001, bias=np.array([0.0001, 0, 0]))
omega = np.array([0.1, 0.05, 0.02])
quat = np.array([1.0, 0.0, 0.0, 0.0])
measurement = gyro.measure(omega, quat)
```

#### Attributes

- `name` (str): Sensor name
- `noise_std` (float): Noise standard deviation
- `bias` (np.ndarray): Bias vector

---

### StarSensor

Measures orientation (quaternion) relative to inertial frame.

#### Constructor

```python
StarSensor(
    name: str,
    noise_std: float = 0.001,
    field_of_view: float = 60.0,
    num_stars: int = 10
)
```

**Parameters:**
- `name` (str): Sensor name
- `noise_std` (float): Standard deviation of orientation noise in radians. Default: 0.001
- `field_of_view` (float): Field of view in degrees. Default: 60.0
- `num_stars` (int): Number of stars tracked. Default: 10

#### Methods

##### `measure(quaternion) -> np.ndarray`

Measure orientation with noise.

**Parameters:**
- `quaternion` (np.ndarray): True quaternion [qw, qx, qy, qz]

**Returns:**
- `np.ndarray`: Measured quaternion [qw, qx, qy, qz]

##### `measure_euler(quaternion) -> np.ndarray`

Measure orientation as Euler angles.

**Parameters:**
- `quaternion` (np.ndarray): True quaternion [qw, qx, qy, qz]

**Returns:**
- `np.ndarray`: Measured Euler angles [roll, pitch, yaw] in radians

**Example:**
```python
from spacedyn.mujoco import StarSensor

star = StarSensor("star_sensor", noise_std=0.001, field_of_view=60.0)
quat = np.array([0.9659, 0.0, 0.2588, 0.0])
measurement = star.measure(quat)
euler = star.measure_euler(quat)
```

#### Attributes

- `name` (str): Sensor name
- `noise_std` (float): Noise standard deviation
- `field_of_view` (float): Field of view in radians
- `num_stars` (int): Number of stars tracked

---

### Accelerometer

Measures linear acceleration in the body frame.

#### Constructor

```python
Accelerometer(
    name: str,
    noise_std: float = 0.01,
    bias: Optional[np.ndarray] = None
)
```

**Parameters:**
- `name` (str): Sensor name
- `noise_std` (float): Standard deviation of acceleration noise in m/s². Default: 0.01
- `bias` (Optional[np.ndarray]): Bias vector [ax, ay, az] in m/s². Default: zeros(3)

#### Methods

##### `measure(acceleration, orientation, gravity=None) -> np.ndarray`

Measure linear acceleration with noise and bias.

**Parameters:**
- `acceleration` (np.ndarray): Linear acceleration in inertial frame [ax, ay, az] m/s²
- `orientation` (Optional[np.ndarray]): Body quaternion for frame transformation
- `gravity` (Optional[np.ndarray]): Gravity vector in inertial frame [gx, gy, gz] m/s²

**Returns:**
- `np.ndarray`: Measured acceleration in body frame [ax, ay, az] m/s²

**Example:**
```python
from spacedyn.mujoco import Accelerometer

accel = Accelerometer("accelerometer", noise_std=0.01, bias=np.array([0.005, 0, 0]))
accel_inertial = np.array([0.1, 0.0, 0.0])
quat = np.array([1.0, 0.0, 0.0, 0.0])
measurement = accel.measure(accel_inertial, quat)
```

#### Attributes

- `name` (str): Sensor name
- `noise_std` (float): Noise standard deviation
- `bias` (np.ndarray): Bias vector

---

### Magnetometer

Measures Earth's magnetic field in the body frame.

#### Constructor

```python
Magnetometer(
    name: str,
    noise_std: float = 0.1,
    magnetic_declination: float = 0.0,
    magnetic_inclination: float = 0.0
)
```

**Parameters:**
- `name` (str): Sensor name
- `noise_std` (float): Standard deviation of magnetic field noise in µT. Default: 0.1
- `magnetic_declination` (float): Magnetic declination angle in radians. Default: 0.0
- `magnetic_inclination` (float): Magnetic inclination angle in radians. Default: 0.0

#### Methods

##### `measure(position, orientation) -> np.ndarray`

Measure magnetic field.

**Parameters:**
- `position` (np.ndarray): Position in inertial frame [x, y, z] m
- `orientation` (np.ndarray): Body quaternion for frame transformation [qw, qx, qy, qz]

**Returns:**
- `np.ndarray`: Measured magnetic field in body frame [Bx, By, Bz] µT

**Example:**
```python
from spacedyn.mujoco import Magnetometer

mag = Magnetometer("magnetometer", noise_std=0.1,
                  magnetic_declination=np.radians(5.0),
                  magnetic_inclination=np.radians(60.0))
position = np.array([7000e3, 0, 0])  # km
quat = np.array([1.0, 0.0, 0.0, 0.0])
measurement = mag.measure(position, quat)
```

#### Attributes

- `name` (str): Sensor name
- `noise_std` (float): Noise standard deviation
- `magnetic_declination` (float): Declination angle in radians
- `magnetic_inclination` (float): Inclination angle in radians

---

## Actuators

### ReactionWheel

Generates torque by exchanging angular momentum with spacecraft.

#### Constructor

```python
ReactionWheel(
    name: str,
    axis: np.ndarray,
    max_torque: float = 0.1,
    max_speed: float = 6000.0,
    inertia: float = 0.01,
    friction: float = 0.0
)
```

**Parameters:**
- `name` (str): Actuator name
- `axis` (np.ndarray): Wheel axis in body frame [x, y, z]
- `max_torque` (float): Maximum torque output in Nm. Default: 0.1
- `max_speed` (float): Maximum angular velocity in rad/s. Default: 6000.0
- `inertia` (float): Wheel moment of inertia in kg·m². Default: 0.01
- `friction` (float): Friction coefficient. Default: 0.0

#### Methods

##### `update(command_torque, dt) -> np.ndarray`

Update reaction wheel state.

**Parameters:**
- `command_torque` (float): Commanded torque in Nm
- `dt` (float): Time step in seconds

**Returns:**
- `np.ndarray`: Output torque vector in body frame [Tx, Ty, Tz] Nm

##### `desaturate(max_speed, desat_torque)`

Desaturate wheel momentum using external torque.

**Parameters:**
- `max_speed` (float): Target maximum speed in rad/s
- `desat_torque` (float): External desaturation torque in Nm

**Example:**
```python
from spacedyn.mujoco import ReactionWheel

rw = ReactionWheel("rw_x", axis=np.array([1, 0, 0]),
                   max_torque=0.1, max_speed=6000.0, inertia=0.01)
output_torque = rw.update(0.05, 0.01)

# Check saturation
if abs(rw.angular_velocity) > rw.max_speed:
    rw.desaturate(5000.0, 0.01)
```

#### Attributes

- `name` (str): Actuator name
- `axis` (np.ndarray): Wheel axis
- `max_torque` (float): Maximum torque
- `max_speed` (float): Maximum speed
- `inertia` (float): Moment of inertia
- `angular_velocity` (float): Current angular velocity in rad/s
- `angular_momentum` (float): Current angular momentum in kg·m²/s
- `friction` (float): Friction coefficient

---

### Thruster

Generates force for translation and attitude control.

#### Constructor

```python
Thruster(
    name: str,
    max_thrust: float = 100.0,
    fuel_mass: float = 10.0,
    specific_impulse: float = 300.0,
    efficiency: float = 0.95
)
```

**Parameters:**
- `name` (str): Actuator name
- `max_thrust` (float): Maximum thrust in N. Default: 100.0
- `fuel_mass` (float): Initial fuel mass in kg. Default: 10.0
- `specific_impulse` (float): Specific impulse in seconds. Default: 300.0
- `efficiency` (float): Thruster efficiency. Default: 0.95

#### Methods

##### `update(throttle, dt) -> np.ndarray`

Update thruster state and generate force.

**Parameters:**
- `throttle` (float): Throttle command (0.0 to 1.0)
- `dt` (float): Time step in seconds

**Returns:**
- `float`: Generated thrust in N

##### `set_force_direction(direction)`

Set force direction in body frame.

**Parameters:**
- `direction` (np.ndarray): Unit vector [x, y, z]

**Example:**
```python
from spacedyn.mujoco import Thruster

thruster = Thruster("thruster_1", max_thrust=100.0,
                    fuel_mass=10.0, specific_impulse=300.0)
thruster.set_force_direction(np.array([1, 0, 0]))
force = thruster.update(0.5, 0.01)  # 50% throttle

# Check fuel
print(f"Fuel remaining: {thruster.fuel_mass} kg")
print(f"Mass flow rate: {thruster.mass_flow_rate} kg/s")
```

#### Attributes

- `name` (str): Actuator name
- `max_thrust` (float): Maximum thrust
- `fuel_mass` (float): Current fuel mass in kg
- `specific_impulse` (float): Specific impulse in seconds
- `efficiency` (float): Efficiency
- `force_direction` (np.ndarray): Force direction vector
- `mass_flow_rate` (float): Current mass flow rate in kg/s
- `is_empty` (bool): True if fuel depleted

---

### MagneticTorquer

Generates torque by interacting with Earth's magnetic field.

#### Constructor

```python
MagneticTorquer(
    name: str,
    axis: np.ndarray,
    max_dipole: float = 10.0,
    max_current: float = 5.0,
    coil_area: float = 1.0,
    turns: int = 1000
)
```

**Parameters:**
- `name` (str): Actuator name
- `axis` (np.ndarray): Coil axis in body frame [x, y, z]
- `max_dipole` (float): Maximum dipole moment in Am². Default: 10.0
- `max_current` (float): Maximum current in A. Default: 5.0
- `coil_area` (float): Coil area in m². Default: 1.0
- `turns` (int): Number of coil turns. Default: 1000

#### Methods

##### `update(command_dipole, magnetic_field) -> np.ndarray`

Update magnetic torquer and generate torque.

**Parameters:**
- `command_dipole` (float): Commanded dipole moment in Am²
- `magnetic_field` (np.ndarray): Magnetic field vector in body frame [Bx, By, Bz] µT

**Returns:**
- `np.ndarray`: Output torque vector in body frame [Tx, Ty, Tz] Nm

##### `compute_command(desired_torque, magnetic_field) -> float`

Compute dipole command for desired torque.

**Parameters:**
- `desired_torque` (np.ndarray): Desired torque [Tx, Ty, Tz] Nm
- `magnetic_field` (np.ndarray): Magnetic field [Bx, By, Bz] µT

**Returns:**
- `float`: Required dipole moment in Am²

**Example:**
```python
from spacedyn.mujoco import MagneticTorquer, Magnetometer

mag = Magnetometer("mag", noise_std=0.1)
mt = MagneticTorquer("mt_x", axis=np.array([1, 0, 0]), max_dipole=10.0)

# Measure magnetic field
B = mag.measure(position, quat)  # Returns µT

# Compute command for desired torque
desired_torque = np.array([0.1, 0, 0])
command = mt.compute_command(desired_torque, B)

# Apply
output_torque = mt.update(command, B)
```

#### Attributes

- `name` (str): Actuator name
- `axis` (np.ndarray): Coil axis
- `max_dipole` (float): Maximum dipole moment
- `max_current` (float): Maximum current
- `coil_area` (float): Coil area
- `turns` (int): Number of turns
- `current_dipole` (float): Current dipole moment
- `current` (float): Current current

---

### ControlMomentGyroscope

High-torque actuator using gimbaled spinning rotor.

#### Constructor

```python
ControlMomentGyroscope(
    name: str,
    gimbal_axis: np.ndarray,
    spin_axis: np.ndarray,
    gimbal_rate_limit: float = np.radians(5.0),
    gimbal_angle_limit: float = np.radians(60.0),
    spin_speed: float = 3000.0,
    rotor_inertia: float = 0.05
)
```

**Parameters:**
- `name` (str): Actuator name
- `gimbal_axis` (np.ndarray): Gimbal rotation axis [x, y, z]
- `spin_axis` (np.ndarray): Rotor spin axis [x, y, z]
- `gimbal_rate_limit` (float): Maximum gimbal rate in rad/s. Default: 5°/s
- `gimbal_angle_limit` (float): Maximum gimbal angle in radians. Default: 60°
- `spin_speed` (float): Rotor spin speed in rad/s. Default: 3000.0
- `rotor_inertia` (float): Rotor moment of inertia in kg·m². Default: 0.05

#### Methods

##### `update(command_rate, dt) -> np.ndarray`

Update CMG state and generate torque.

**Parameters:**
- `command_rate` (float): Commanded gimbal rate in rad/s
- `dt` (float): Time step in seconds

**Returns:**
- `np.ndarray`: Output torque vector in body frame [Tx, Ty, Tz] Nm

##### `check_singularity() -> bool`

Check if CMG is near singularity.

**Returns:**
- `bool`: True if near singularity

##### `escape_singularity()`

Perform singularity escape maneuver.

**Example:**
```python
from spacedyn.mujoco import ControlMomentGyroscope
import numpy as np

cmg = ControlMomentGyroscope("cmg_1",
                             gimbal_axis=np.array([0, 1, 0]),
                             spin_axis=np.array([0, 0, 1]),
                             gimbal_rate_limit=np.radians(5.0))

# Apply command
output_torque = cmg.update(np.radians(1.0), 0.01)  # 1 deg/s

# Check singularity
if cmg.singularity:
    print("CMG in singularity!")
    cmg.escape_singularity()
```

#### Attributes

- `name` (str): Actuator name
- `gimbal_axis` (np.ndarray): Gimbal axis
- `spin_axis` (np.ndarray): Rotor spin axis
- `gimbal_rate_limit` (float): Maximum gimbal rate
- `gimbal_angle_limit` (float): Maximum gimbal angle
- `spin_speed` (float): Rotor spin speed
- `rotor_inertia` (float): Rotor inertia
- `gimbal_angle` (float): Current gimbal angle
- `singularity` (bool): True if in singularity
- `angular_momentum` (float): Rotor angular momentum
- `output_torque` (np.ndarray): Output torque vector

---

## Usage Patterns

### Sensor Fusion

Combine multiple sensors for robust estimation:

```python
from spacedyn.mujoco import Gyroscope, StarSensor
from spacedyn import CoordinateTransforms

gyro = Gyroscope("gyro", noise_std=0.001)
star = StarSensor("star_sensor", noise_std=0.001)

# Complementary filter
alpha = 0.98  # High-pass for gyro
omega = gyro.measure(omega_true, quat)
quat_est = star.measure(quat_true)

# Integrate gyro for high-frequency response
dt = 0.01
for i in range(100):
    omega = gyro.measure(omega_true, quat_est)
    quat_gyro = integrate_quaternion(quat_est, omega, dt)
    quat_est = (1 - alpha) * quat_gyro + alpha * star.measure(quat_true)
    quat_est = quat_est / np.linalg.norm(quat_est)
```

### Actuator Redundancy

Use multiple actuators for fault tolerance:

```python
from spacedyn.mujoco import ReactionWheel, MagneticTorquer

rw = ReactionWheel("rw_x", axis=np.array([1, 0, 0]), max_torque=0.1)
mt = MagneticTorquer("mt_x", axis=np.array([1, 0, 0]), max_dipole=10.0)

# Primary control with reaction wheel
torque_command = 0.05
rw_torque = rw.update(torque_command, dt)

# Backup with magnetic torquer if RW saturated
if abs(rw.angular_velocity) > rw.max_speed * 0.9:
    mt_torque = mt.update(5.0, B)  # Use magnetic torquer
    total_torque = rw_torque + mt_torque
```

### Closed-Loop Control

Integrate sensors and actuators for feedback control:

```python
from spacedyn.mujoco import Gyroscope, ReactionWheel
from spacedyn.control import PDController

# Setup
gyro = Gyroscope("gyro", noise_std=0.001)
rw = ReactionWheel("rw_x", axis=np.array([1, 0, 0]))
controller = PDController(kp=10.0, kd=5.0)

# Control loop
target_omega = np.array([0.1, 0, 0])
for i in range(1000):
    # Measure
    omega_measured = gyro.measure(omega_true, quat)

    # Compute control
    torque = controller.update(target_omega, omega_measured, dt)

    # Apply
    output_torque = rw.update(torque, dt)
```

## Performance Considerations

1. **Sensor Noise**: Higher noise values increase computation time for Kalman filters
2. **Actuator Saturation**: Check saturation status before using output torque
3. **CMG Singularities**: Implement singularity avoidance algorithms
4. **Fuel Consumption**: Monitor thruster fuel mass during long simulations

## Error Handling

```python
try:
    measurement = gyro.measure(omega, quat)
except ValueError as e:
    print(f"Invalid sensor configuration: {e}")

try:
    output_torque = rw.update(command, dt)
except RuntimeError as e:
    print(f"Actuator saturated: {e}")
    # Fallback to backup actuator
```

## See Also

- [MuJoCo Integration Guide](MUJOCO_INTEGRATION.md)
- [Examples](../examples/)
- [API Reference](API_REFERENCE.md)
