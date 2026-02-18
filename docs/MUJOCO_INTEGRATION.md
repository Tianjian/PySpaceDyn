# MuJoCo Integration Guide

This guide explains how to use PySpaceDyn with MuJoCo physics engine for high-performance space robot simulation.

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Creating MuJoCo Models](#creating-mujoco-models)
- [Running Simulations](#running-simulations)
- [Sensor Models](#sensor-models)
- [Actuator Models](#actuator-models)
- [Visualization](#visualization)
- [Advanced Features](#advanced-features)
- [Examples](#examples)
- [Performance Tips](#performance-tips)

## Installation

MuJoCo is an optional dependency for PySpaceDyn. To install it:

```bash
pip install mujoco>=3.0.0
```

For visualization capabilities:

```bash
pip install mujoco-python-viewer
```

## Quick Start

Here's a minimal example to get started:

```python
import numpy as np
from spacedyn.models import create_simple_2link_model
from spacedyn.mujoco import create_mujoco_model_from_parameters, MujocoSimulator

# Create model parameters
params = create_simple_2link_model()

# Build MuJoCo model
model, data = create_mujoco_model_from_parameters(params)

# Create simulator
sim = MujocoSimulator(model, data)

# Run simulation
dt = model.opt.timestep
for step in range(1000):
    sim.step()
    # Access state
    state = sim.get_state()
```

## Creating MuJoCo Models

### From ModelParameters

The easiest way to create MuJoCo models is from PySpaceDyn's `ModelParameters`:

```python
from spacedyn.models import ModelParameters, LinkParameters, JointParameters
from spacedyn.mujoco import create_mujoco_model_from_parameters

# Create link parameters
base = LinkParameters(
    mass=100.0,
    inertia=np.diag([50.0, 50.0, 50.0]),
    center_of_mass=np.array([0, 0, 0]),
    length=1.0
)

link = LinkParameters(
    mass=5.0,
    inertia=np.diag([0.5, 0.5, 0.5]),
    center_of_mass=np.array([0.25, 0, 0]),
    length=0.5
)

joint = JointParameters(
    joint_type="R",
    axis=np.array([0, 1, 0]),
    position=np.array([0.5, 0, 0])
)

# Create model
params = ModelParameters(
    num_links=1,
    base_params=base,
    link_params=[link],
    joint_params=[joint],
    connectivity=np.array([-1]),
    end_effectors=[0]
)

# Build MuJoCo model
model, data = create_mujoco_model_from_parameters(params, verbose=True)
```

### Using MujocoModelBuilder

For more control over the XML generation:

```python
from spacedyn.mujoco import MujocoModelBuilder

builder = MujocoModelBuilder(params)
model = builder.build()
```

### Custom XML

You can also save the generated XML and modify it:

```python
builder = MujocoModelBuilder(params)
xml_str = builder._build_xml()

# Save to file
builder.save_xml("custom_model.xml")

# Modify XML if needed
# ...

# Load modified model
import mujoco
model = mujoco.MjModel.from_xml_path("custom_model.xml")
```

## Running Simulations

### Basic Simulation Loop

```python
from spacedyn.mujoco import MujocoSimulator

sim = MujocoSimulator(model, data)
dt = model.opt.timestep
duration = 10.0
n_steps = int(duration / dt)

for i in range(n_steps):
    sim.step()

# Get final state
state = sim.get_state()
print(f"Final position: {state.base_position}")
```

### With Control Input

```python
# Control input array (size: num_joints)
control = np.array([0.5])  # Joint torque

for i in range(n_steps):
    sim.step(control)
```

### Using Control Callback

```python
def pd_control(state):
    """PD controller."""
    q = state.joint_angles
    qd = state.joint_velocities
    target_q = np.array([0.5])

    # PD gains
    Kp = 10.0
    Kd = 5.0

    return Kp * (target_q - q) - Kd * qd

sim.set_control_callback(pd_control)
for i in range(n_steps):
    sim.step()
```

### Context Manager

```python
with MujocoSimulator(model, data) as sim:
    for i in range(n_steps):
        sim.step()
    # Resources cleaned up automatically
```

## Sensor Models

PySpaceDyn provides several sensor models for realistic spacecraft simulation.

### Gyroscope

Measures angular velocity in the body frame:

```python
from spacedyn.mujoco import Gyroscope

gyro = Gyroscope(
    name="gyro",
    noise_std=0.001,  # rad/s
    bias=np.array([0.0001, -0.0001, 0.0])
)

# Measurement
omega = np.array([0.1, 0.05, 0.02])  # Angular velocity
quat = np.array([1.0, 0.0, 0.0, 0.0])  # Orientation
measurement = gyro.measure(omega, quat)
```

### Star Sensor

Measures orientation (quaternion):

```python
from spacedyn.mujoco import StarSensor

star = StarSensor(
    name="star_sensor",
    noise_std=0.001,  # rad
    field_of_view=60.0,  # degrees
    num_stars=10
)

# Measurement
quat = np.array([1.0, 0.0, 0.0, 0.0])
measurement = star.measure(quat)

# Get Euler angles
euler = star.measure_euler(quat)
```

### Accelerometer

Measures linear acceleration:

```python
from spacedyn.mujoco import Accelerometer

accel = Accelerometer(
    name="accelerometer",
    noise_std=0.01,  # m/s²
    bias=np.array([0.005, -0.003, 0.002])
)

# Measurement
accel_inertial = np.array([0.1, 0.0, 0.0])
quat = np.array([1.0, 0.0, 0.0, 0.0])
measurement = accel.measure(accel_inertial, quat)
```

### Magnetometer

Measures Earth's magnetic field:

```python
from spacedyn.mujoco import Magnetometer

mag = Magnetometer(
    name="magnetometer",
    noise_std=0.1,  # µT
    magnetic_declination=np.radians(5.0),
    magnetic_inclination=np.radians(60.0)
)

# Measurement
position = np.array([7000e3, 0, 0])  # km
quat = np.array([1.0, 0.0, 0.0, 0.0])
measurement = mag.measure(position, quat)
```

## Actuator Models

### Reaction Wheel

Angular momentum exchange for attitude control:

```python
from spacedyn.mujoco import ReactionWheel

rw = ReactionWheel(
    name="rw_x",
    axis=np.array([1, 0, 0]),
    max_torque=0.1,  # Nm
    max_speed=6000.0,  # rad/s
    inertia=0.01  # kg·m²
)

# Apply command
command_torque = np.array([0.05])
output_torque = rw.update(command_torque, dt)

# Get state
print(f"Angular velocity: {rw.angular_velocity} rad/s")
print(f"Angular momentum: {rw.angular_momentum} kg·m²/s")

# Momentum desaturation
rw.desaturate(max_speed=5000.0, desat_torque=0.01)
```

### Thruster

Force generation for translation and attitude control:

```python
from spacedyn.mujoco import Thruster

thruster = Thruster(
    name="thruster_1",
    max_thrust=100.0,  # N
    fuel_mass=10.0,  # kg
    specific_impulse=300.0  # s
)

# Apply command
throttle = 0.5  # 50% throttle
force = thruster.update(throttle, dt)

# Get state
print(f"Force: {force} N")
print(f"Fuel remaining: {thruster.fuel_mass} kg")
print(f"Mass flow rate: {thruster.mass_flow_rate} kg/s")
```

### Magnetic Torquer

Attitude control using Earth's magnetic field:

```python
from spacedyn.mujoco import MagneticTorquer, Magnetometer

mag = Magnetometer("mag", noise_std=0.1)
mt = MagneticTorquer(
    name="mt_x",
    axis=np.array([1, 0, 0]),
    max_dipole=10.0  # Am²
)

# Measure magnetic field
B = mag.measure(position, quat)

# Compute command (for desired torque)
desired_torque = np.array([0.1, 0.0, 0.0])
command = mt.compute_command(desired_torque, B)

# Apply
output_torque = mt.update(command, B)
```

### Control Moment Gyroscope (CMG)

High-torque attitude control:

```python
from spacedyn.mujoco import ControlMomentGyroscope

cmg = ControlMomentGyroscope(
    name="cmg_1",
    gimbal_axis=np.array([0, 1, 0]),
    spin_axis=np.array([0, 0, 1]),
    gimbal_rate_limit=np.radians(5.0),  # rad/s
    gimbal_angle_limit=np.radians(60.0)  # rad
)

# Apply command
command_rate = np.radians(1.0)  # 1 deg/s
output_torque = cmg.update(command_rate, dt)

# Check for singularity
if cmg.singularity:
    print("CMG in singularity!")
    # Escape maneuver
    cmg.escape_singularity()
```

## Visualization

### MuJoCo Viewer

```python
import mujoco

# Create model
model, data = create_mujoco_model_from_parameters(params)

# Launch viewer
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        sim.step()
        viewer.sync()
```

### Matplotlib Plots

```python
import matplotlib.pyplot as plt

# Record data during simulation
times = []
positions = []
for i in range(n_steps):
    sim.step()
    state = sim.get_state()
    times.append(sim.time)
    positions.append(state.base_position.copy())

# Plot
plt.figure()
plt.plot(times, positions)
plt.xlabel('Time (s)')
plt.ylabel('Position (m)')
plt.show()
```

### Custom Visualization

See `examples/12_advanced_visualization.py` for advanced visualization techniques including:
- 3D trajectory plots
- Attitude dynamics visualization
- Sensor data plotting
- Animation generation

## Advanced Features

### State Synchronization

Bidirectional state synchronization between PySpaceDyn and MuJoCo:

```python
from spacedyn import SpaceDynState, CoordinateTransforms

# Set initial state
initial_state = SpaceDynState(
    base_position=np.array([1.0, 0, 0]),
    base_orientation=np.eye(3),
    base_velocity=np.array([0.1, 0, 0]),
    base_angular_velocity=np.array([0.0, 0.0, 0.1])
)
sim.set_state(initial_state)

# Get current state
current_state = sim.get_state()
```

### Multi-Robot Simulation

Create multiple MuJoCo models for multi-robot scenarios:

```python
robots = []
for i in range(3):
    model, data = create_mujoco_model_from_parameters(params)
    sim = MujocoSimulator(model, data)
    robots.append(sim)

# Simulate together
for step in range(n_steps):
    for robot in robots:
        robot.step()
```

### Contact Dynamics

MuJoCo automatically handles contact detection and collision response:

```python
# Check contacts
ncon = sim.data.ncon
print(f"Number of contacts: {ncon}")

for i in range(ncon):
    contact = sim.data.contact[i]
    force = np.linalg.norm(contact.force)
    normal = contact.frame[:3]
    print(f"Contact {i}: force={force:.2f} N")
```

## Examples

### Basic Simulation

See `examples/07_mujoco_basic.py` for a complete example.

### Sensor Modeling

See `examples/08_sensor_modeling.py` for sensor integration.

### Actuator Control

See `examples/09_actuator_control.py` for actuator usage.

### Attitude Estimation

See `examples/10_attitude_estimation.py` for sensor fusion.

### Formation Flying

See `examples/11_formation_flying.py` for multi-robot control.

### Advanced Visualization

See `examples/12_advanced_visualization.py` for visualization techniques.

### Contact Dynamics

See `examples/13_contact_dynamics.py` for contact simulation.

## Performance Tips

### 1. Use Appropriate Time Steps

```python
# For real-time simulation
model.opt.timestep = 0.002  # 500 Hz

# For high-fidelity simulation
model.opt.timestep = 0.0001  # 10 kHz
```

### 2. Batch Data Recording

```python
# Instead of storing every step
positions = []
for i in range(n_steps):
    sim.step()
    positions.append(sim.data.qpos.copy())  # Slow

# Use numpy arrays and less frequent recording
recording_interval = 10
positions = []
for i in range(n_steps):
    sim.step()
    if i % recording_interval == 0:
        positions.append(sim.data.qpos.copy())
positions = np.array(positions)  # Faster
```

### 3. Disable Visualization During Batch Runs

```python
# Set render to false for faster simulation
mujoco.mj_forward(model, data)  # Physics only
# vs
mujoco.mj_step(model, data)  # Physics + rendering
```

### 4. Use Multiple Steps per Control Update

```python
# Run multiple physics steps per control cycle
control_interval = 10
physics_steps_per_control = 10

for control_step in range(n_steps // control_interval):
    # Update control
    control = compute_control()
    # Run physics
    for _ in range(physics_steps_per_control):
        sim.step(control)
```

## Troubleshooting

### MuJoCo Not Found

**Error**: `ImportError: MuJoCo is not installed`

**Solution**: Install MuJoCo
```bash
pip install mujoco>=3.0.0
```

### Model Building Errors

**Error**: `ValueError: XML Error: ...`

**Solution**: Check ModelParameters for:
- Valid mass and inertia matrices
- Correct connectivity matrix
- Proper joint limits

### Performance Issues

**Symptom**: Simulation running slowly

**Solutions**:
- Increase time step
- Reduce recording frequency
- Disable visualization
- Use fewer contact points

### Numerical Instability

**Symptom**: Simulation diverges or crashes

**Solutions**:
- Decrease time step
- Check for singularities
- Verify joint limits
- Add damping

## Solar Array Integration

PySpaceDyn provides specialized tools for simulating spacecraft with solar arrays.

### Solar Array MuJoCo Models

```python
from spacedyn.models import SolarWingConfig, create_simple_solar_satellite
from spacedyn.mujoco import create_mujoco_model_from_satellite

# Create solar wings
left_wing = SolarWingConfig(
    position=np.array([-1.5, 0, 0]),
    axis="left",
    num_panels=2,
    panel_length=5.0,
    panel_width=2.0,
    is_flexible=True,
    num_modes=5
)

# Create satellite
satellite = create_simple_solar_satellite(
    body_mass=100.0,
    left_wing=left_wing,
    right_wing=left_wing  # Use same config for right
)

# Build MuJoCo model
model, data = create_mujoco_model_from_satellite(satellite)
```

### Orbital Robot Simulator

Coupled orbital-attitude-manipulator simulation:

```python
from spacedyn.orbital import OrbitalElements
from spacedyn.mujoco import OrbitalRobotSimulator

# Define orbit
orbit = OrbitalElements(
    semimajor_axis=7000e3,  # 7000 km
    eccentricity=0.001,
    inclination=np.radians(51.6)
)

# Create coupled simulator
sim = OrbitalRobotSimulator(
    model=model,
    data=data,
    orbit=orbit,
    satellite=satellite
)

# Step with coupled dynamics
dt = 0.01
for step in range(10000):
    # Orbital-attitude-manipulator coupling
    sim.step_coupled(dt)
    
    # Get full state
    state = sim.get_full_state()
    print(f"Power: {state['power']/1000:.1f} kW")
```

### Solar Cell Textures

Generate realistic solar cell textures:

```python
from spacedyn.mujoco import SolarArrayVisualization

# Create MuJoCo XML for solar cells
xml = SolarArrayVisualization.create_solar_cell_texture_xml(cell_size=0.1)

# This generates:
# - Checkerboard texture pattern
# - Solar cell material definition
# - Proper texrepeat for realistic appearance
```

## Mission Scenarios

Pre-built mission scenarios for space operations:

```python
from spacedyn.mujoco import MissionScenarios, MissionExecutor

# Solar deployment scenario
scenario = MissionScenarios.solar_deployment_scenario()

# Execute scenario
executor = MissionExecutor(scenario)
executor.start()

while not executor.is_complete():
    executor.step(dt=0.01)
    
    # Get telemetry
    telemetry = executor.get_telemetry()
```

### Available Scenarios

1. **Solar Deployment** - Sequential solar array deployment with vibration suppression
2. **Satellite Grasping** - Approach, capture, and berthing operations
3. **Debris Removal** - Non-cooperative target capture and deorbit

## Visualization Tools

### Solar Array Visualization

```python
from spacedyn.mujoco import SolarArrayVisualization

viz = SolarArrayVisualization(figsize=(12, 8))

# Deployment sequence
viz.plot_deployment_sequence(
    times=time_array,
    wing_angles={'left': left_angles, 'right': right_angles},
    power=power_array,
    save_path='deployment.png'
)

# Flexible mode shapes
viz.plot_flexible_mode(
    mode_shapes=mode_arrays,
    frequencies=[0.5, 1.2, 2.8],
    wing_length=10.0,
    save_path='modes.png'
)

# Power generation analysis
viz.plot_power_generation(
    times=time_array,
    power=power_array,
    save_path='power.png'
)

# Mission dashboard
viz.create_summary_dashboard(
    times=time_array,
    wing_angles={'left': left_angles, 'right': right_angles},
    power=power_array,
    save_path='dashboard.png'
)
```

### Mission Timeline

```python
# Visualize mission phases
phases = [
    {'name': 'Initialization', 'start_time': 0, 'duration': 60},
    {'name': 'Deployment', 'start_time': 60, 'duration': 120},
    {'name': 'Operation', 'start_time': 180, 'duration': 180}
]
viz.plot_mission_timeline(phases, save_path='timeline.png')
```

## Examples

### Basic Simulation

See `examples/07_mujoco_basic.py` for a complete example.

### Sensor Modeling

See `examples/08_sensor_modeling.py` for sensor integration.

### Actuator Control

See `examples/09_actuator_control.py` for actuator usage.

### Attitude Estimation

See `examples/10_attitude_estimation.py` for sensor fusion.

### Formation Flying

See `examples/11_formation_flying.py` for multi-robot control.

### Advanced Visualization

See `examples/12_advanced_visualization.py` for visualization techniques.

### Contact Dynamics

See `examples/13_contact_dynamics.py` for contact simulation.

### Solar Array Satellite

See `examples/24_solar_satellite_demo.py` for solar array modeling.

### Solar Flexible Dynamics

See `examples/25_solar_flexible_dynamics.py` for flexible dynamics.

### Solar Power Tracking

See `examples/26_solar_power_tracking.py` for sun tracking control.

### Robot with Solar Wings

See `examples/27_robot_with_solar_wings.py` for space robot simulation.

### Complete Spacecraft Mission

See `examples/28_complete_spacecraft.py` for integrated mission simulation.

## Performance Tips

### 1. Use Appropriate Time Steps

```python
# For real-time simulation
model.opt.timestep = 0.002  # 500 Hz

# For high-fidelity simulation
model.opt.timestep = 0.0001  # 10 kHz

# For flexible structures, use smaller steps
model.opt.timestep = 0.00005  # 20 kHz
```

### 2. Batch Data Recording

```python
# Instead of storing every step
positions = []
for i in range(n_steps):
    sim.step()
    positions.append(sim.data.qpos.copy())  # Slow

# Use numpy arrays and less frequent recording
recording_interval = 10
positions = []
for i in range(n_steps):
    sim.step()
    if i % recording_interval == 0:
        positions.append(sim.data.qpos.copy())
positions = np.array(positions)  # Faster
```

### 3. Disable Visualization During Batch Runs

```python
# Set render to false for faster simulation
mujoco.mj_forward(model, data)  # Physics only
# vs
mujoco.mj_step(model, data)  # Physics + rendering
```

### 4. Use Multiple Steps per Control Update

```python
# Run multiple physics steps per control cycle
control_interval = 10
physics_steps_per_control = 10

for control_step in range(n_steps // control_interval):
    # Update control
    control = compute_control()
    # Run physics
    for _ in range(physics_steps_per_control):
        sim.step(control)
```

### 5. Optimize Flexible Model Complexity

```python
# Reduce number of modes for faster simulation
wing_config = SolarWingConfig(
    num_modes=3,  # Instead of 5 or 7
    ...
)

# Use rigid wings if flexibility not critical
wing_config = SolarWingConfig(
    is_flexible=False,
    ...
)
```

### 6. Use Efficient Data Structures

```python
# Pre-allocate arrays
n_steps = 10000
state_log = {
    'time': np.zeros(n_steps),
    'position': np.zeros((n_steps, 3)),
    'attitude': np.zeros((n_steps, 4))
}

# Fill in loop
for i in range(n_steps):
    sim.step()
    state = sim.get_state()
    state_log['time'][i] = sim.time
    state_log['position'][i] = state.base_position
    state_log['attitude'][i] = state.base_orientation
```

## Troubleshooting

### MuJoCo Not Found

**Error**: `ImportError: MuJoCo is not installed`

**Solution**: Install MuJoCo
```bash
pip install mujoco>=3.0.0
```

### Model Building Errors

**Error**: `ValueError: XML Error: ...`

**Solution**: Check ModelParameters for:
- Valid mass and inertia matrices
- Correct connectivity matrix
- Proper joint limits

### Performance Issues

**Symptom**: Simulation running slowly

**Solutions**:
- Increase time step
- Reduce recording frequency
- Disable visualization
- Use fewer contact points
- Reduce number of flexible modes

### Numerical Instability

**Symptom**: Simulation diverges or crashes

**Solutions**:
- Decrease time step
- Check for singularities
- Verify joint limits
- Add damping

### Solar Array Vibration

**Symptom**: Excessive vibration during deployment

**Solutions**:
- Use `VibrationSuppressor` for active damping
- Reduce deployment speed
- Increase structural stiffness
- Add damping to joints

### Low Power Generation

**Symptom**: Solar power output is lower than expected

**Solutions**:
- Check solar panel efficiency (should be ~0.28)
- Verify deployment angle (should be near π for maximum power)
- Check sun incidence angle
- Verify attitude quaternion is correctly normalized

## Additional Resources

- [MuJoCo Documentation](https://mujoco.readthedocs.io/)
- [PySpaceDyn API Reference](../API_REFERENCE.md)
- [Space Robot Guide](./SPACE_ROBOT_GUIDE.md)
- [Examples](../examples/)
- [Design Document](../DESIGN.md)
