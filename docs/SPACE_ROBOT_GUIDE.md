# PySpaceDyn Space Robot Guide

## Table of Contents
1. [Introduction](#introduction)
2. [Quick Start](#quick-start)
3. [Solar Array Models](#solar-array-models)
4. [Manipulator Configuration](#manipulator-configuration)
5. [Mission Scenarios](#mission-scenarios)
6. [Visualization Tools](#visualization-tools)
7. [Advanced Topics](#advanced-topics)
8. [Examples](#examples)
9. [Troubleshooting](#troubleshooting)

---

## Introduction

The PySpaceDyn Space Robot module provides comprehensive tools for simulating spacecraft with solar arrays and manipulator arms. This guide covers:

- **Solar array modeling** with flexible dynamics
- **Manipulator arms** with reaction space control
- **Mission scenarios** for space operations
- **Visualization tools** for analysis

### Key Features

- Realistic solar array deployment and power generation
- Flexible body dynamics for large structures
- Coupled orbital-attitude-manipulator simulation
- Pre-built mission scenarios
- Comprehensive visualization and analysis tools

### Installation

```bash
pip install pyspacedyn[mujoco]  # Install with MuJoCo support
```

---

## Quick Start

### Basic Solar Array Satellite

```python
from spacedyn.models import create_simple_solar_satellite

# Create satellite with solar wings
satellite = create_simple_solar_satellite(
    body_mass=100.0,
    body_size=[1.0, 1.0, 1.0],
    left_wing={'num_panels': 2, 'panel_length': 5.0},
    right_wing={'num_panels': 2, 'panel_length': 5.0}
)

print(f"Total mass: {satellite.total_mass:.1f} kg")
```

### Space Robot with Manipulator

```python
from spacedyn.models import (
    SolarWingConfig,
    ManipulatorConfig,
    create_space_robot_with_solar_wings
)

# Configure solar wings
left_wing = SolarWingConfig(
    position=np.array([-1.5, 0, 0]),
    axis="left",
    num_panels=2,
    panel_length=5.0,
    panel_width=2.0,
    efficiency=0.28
)

right_wing = SolarWingConfig(
    position=np.array([1.5, 0, 0]),
    axis="right",
    num_panels=2,
    panel_length=5.0,
    panel_width=2.0,
    efficiency=0.28
)

# Configure manipulator
manipulator = ManipulatorConfig(
    num_joints=7,
    link_lengths=[0.5, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1],
    gripper_type="parallel"
)

# Create space robot
robot = create_space_robot_with_solar_wings(
    body_mass=150.0,
    left_wing=left_wing,
    right_wing=right_wing,
    manipulator=manipulator
)
```

### Mission Execution

```python
from spacedyn.mujoco import MissionScenarios, MissionExecutor

# Get predefined scenario
scenario = MissionScenarios.solar_deployment_scenario()

# Create executor
executor = MissionExecutor(scenario)

# Start mission
executor.start()

# Run simulation
for _ in range(1000):
    executor.step(dt=0.01)
    if executor.is_complete():
        break

# Get results
progress = executor.get_progress()
```

---

## Solar Array Models

### SolarWingConfig

The `SolarWingConfig` class defines solar array geometry and properties:

```python
from spacedyn.models import SolarWingConfig

wing = SolarWingConfig(
    position=np.array([1.0, 0, 0]),      # Mount position [m]
    axis="right",                         # "left" or "right"
    num_panels=2,                         # Number of panels
    panel_length=5.0,                     # Single panel length [m]
    panel_width=2.0,                      # Single panel width [m]
    panel_thickness=0.02,                  # Panel thickness [m]
    material_density=2700.0,              # Aluminum density [kg/m³]
    elastic_modulus=69e9,                 # Young's modulus [Pa]
    deployment_angle=0.0,                # Current deployment angle [rad]
    max_deployment_angle=np.pi,            # Max deployment angle [rad]
    deployment_speed=0.05,                # Deployment speed [rad/s]
    is_flexible=True,                      # Enable flexible dynamics
    num_modes=5,                          # Number of vibration modes
    efficiency=0.28,                      # Solar cell efficiency
    specular_reflectance=0.1,             # Specular reflectance
    diffuse_reflectance=0.2               # Diffuse reflectance
)
```

#### Key Methods

**get_total_mass()**
```python
mass = wing.get_total_mass()  # Returns total wing mass [kg]
```

**get_power_output()**
```python
sun_vector = np.array([1.0, 0, 0])  # Sun direction [ECI]
attitude_matrix = np.eye(3)           # Body-to-ECI rotation
deployment_angle = np.pi              # Deployment angle [rad]

power = wing.get_power_output(sun_vector, attitude_matrix, deployment_angle)
```

**get_inertia_at_mount()**
```python
inertia = wing.get_inertia_at_mount()  # Returns 3x3 inertia tensor [kg·m²]
```

### Deployment Dynamics

Solar array deployment uses S-curve profiles for smooth deployment:

```python
from spacedyn.control import SolarDeploymentController

# Create deployment controller
controller = SolarDeploymentController(
    wing_configs=[left_wing, right_wing],
    deployment_speed=0.05,
    max_torque=50.0
)

# Start deployment
controller.start_deployment_sequence()

# Compute deployment torques
wing_angles = [0.0, 0.0]  # Current angles
wing_velocities = [0.0, 0.0]  # Current velocities
wing_vibrations = [np.zeros(5), np.zeros(5)]  # Modal states

torques = controller.compute_deployment_torques(
    wing_angles, wing_velocities, wing_vibrations, dt=0.01
)
```

### Flexible Dynamics

Large solar arrays exhibit flexible vibrations. The system supports modal analysis:

```python
from spacedyn.flexible import ModalAnalysis

# Perform modal analysis
modal = ModalAnalysis(num_modes=5)
mode_shapes, frequencies = modal.analyze_beam(
    length=10.0,          # Wing length [m]
    mass_per_length=10.0,  # Mass per unit length [kg/m]
    stiffness=1e6          # Bending stiffness [N·m²]
)

# Mode 1 frequency: ~0.5 Hz
# Mode 2 frequency: ~1.2 Hz
# etc.
```

---

## Manipulator Configuration

### ManipulatorConfig

```python
from spacedyn.models import ManipulatorConfig

manipulator = ManipulatorConfig(
    num_joints=7,                     # Degrees of freedom
    link_lengths=[0.5, 0.5, ...],    # Link lengths [m]
    link_masses=[5.0, 4.0, ...],     # Link masses [kg]
    joint_types=['R', 'R', ...],       # 'R' for revolute
    joint_axes=[...],                  # Joint rotation axes
    gripper_type="parallel",            # gripper type
    gripper_force=50.0,                # Gripper force [N]
    gripper_mass=1.0                  # Gripper mass [kg]
)
```

### Reaction Space Control

Free-floating robots require careful control to minimize base disturbance:

```python
from spacedyn.control import ReactionSpaceController

# Create reaction-aware controller
controller = ReactionSpaceController(
    manipulator=manipulator,
    base_inertia=np.diag([100, 150, 100])  # Base inertia [kg·m²]
)

# Compute control with reaction compensation
tau = controller.compute_reaction_aware_torque(
    q=joint_angles,
    dq=joint_velocities,
    x_target=target_position,
    R_target=target_attitude,
    J=jacobian_matrix,
    J_dot=jacobian_derivative
)
```

### Task Priority Control

Multi-task control with priority ordering:

```python
from spacedyn.control import TaskPriorityController

controller = TaskPriorityController(num_tasks=3)

# Define tasks
tasks = [
    {'name': 'position', 'priority': 1, 'gain': 50.0},
    {'name': 'attitude', 'priority': 2, 'gain': 30.0},
    {'name': 'joint_limits', 'priority': 3, 'gain': 10.0}
]

# Compute control
tau = controller.compute_control(q, dq, tasks)
```

---

## Mission Scenarios

### Predefined Scenarios

**Solar Deployment**
```python
scenario = MissionScenarios.solar_deployment_scenario()
```
- 5 phases, 300 seconds total
- Initial attitude capture
- Sequential wing deployment
- Vibration suppression

**Satellite Grasping**
```python
scenario = MissionScenarios.grasping_scenario()
```
- 5 phases, 600 seconds total
- Relative navigation
- Visual tracking and alignment
- Grasping and berthing

**Debris Removal**
```python
scenario = MissionScenarios.debris_removal_scenario()
```
- 4 phases, 900 seconds total
- Target search and characterization
- Tumble matching
- Deorbit maneuver

### Custom Scenarios

```python
from spacedyn.mujoco import MissionPlanner

planner = MissionPlanner()

# Create custom scenario
scenario = planner.create_custom_scenario(
    name='my_mission',
    phases=[
        {
            'name': 'phase1',
            'duration': 60,
            'actions': ['action1', 'action2'],
            'target_value': 1.0
        },
        ...
    ]
)

# Modify existing phase
planner.modify_phase(
    scenario, 'phase1',
    duration=120,
    actions=['action1', 'action2', 'action3']
)
```

### Mission Execution

```python
from spacedyn.mujoco import MissionExecutor

executor = MissionExecutor(scenario)

# Register custom action handlers
def custom_action_handler(phase, current_time):
    # Custom action logic
    return action_output

executor.register_handler('custom_action', custom_action_handler)

# Execute
executor.start()
while not executor.is_complete():
    executor.step(dt=0.01)

# Get telemetry
telemetry = executor.get_telemetry()
progress = executor.get_progress()
```

---

## Visualization Tools

### SolarArrayVisualization

```python
from spacedyn.mujoco import SolarArrayVisualization

viz = SolarArrayVisualization(figsize=(12, 8))
```

#### Deployment Visualization

```python
# Plot deployment sequence
viz.plot_deployment_sequence(
    times=time_array,
    wing_angles={'left': left_angles, 'right': right_angles},
    wing_velocities={'left': left_vel, 'right': right_vel},
    power=power_array,
    save_path='deployment.png'
)
```

#### Flexible Mode Visualization

```python
# Plot vibration mode shapes
viz.plot_flexible_mode(
    mode_shapes=mode_shape_arrays,
    frequencies=[0.5, 1.2, 2.8, ...],
    wing_length=10.0,
    save_path='modes.png'
)
```

#### Power Analysis

```python
# Power generation analysis
viz.plot_power_generation(
    times=time_array,
    power=power_array,
    target_power=15000,  # Target power [W]
    save_path='power.png'
)
```

#### Mission Dashboard

```python
# Comprehensive summary dashboard
viz.create_summary_dashboard(
    times=time_array,
    wing_angles={'left': left_angles, 'right': right_angles},
    power=power_array,
    save_path='dashboard.png'
)
```

#### Mission Timeline

```python
# Visualize mission phases
phases = [
    {'name': 'Phase 1', 'start_time': 0, 'duration': 60},
    {'name': 'Phase 2', 'start_time': 60, 'duration': 120},
    ...
]
viz.plot_mission_timeline(phases, save_path='timeline.png')
```

---

## Advanced Topics

### Coupled Dynamics

Orbital-attitude-manipulator coupling:

```python
from spacedyn.control import CoupledDynamicsController

controller = CoupledDynamicsController()

# Orbital state: [rx, ry, rz, vx, vy, vz]
# Attitude state: [qw, qx, qy, qz, wx, wy, wz]
# Manipulator state: [q1, q2, ..., q7]

tau_coupled = controller.compute_coupled_control(
    orbital_state=orbital_state,
    attitude_state=attitude_state,
    manipulator_state=manipulator_state,
    reference_orbital=ref_orbit,
    reference_attitude=ref_attitude,
    reference_manipulator=ref_manipulator
)
```

### Sun Tracking

```python
from spacedyn.control import SunTrackingController

tracker = SunTrackingController(
    max_tracking_rate=np.deg2rad(2.0),
    power_weight=1.0,
    torque_weight=0.1
)

# Compute optimal angles
sun_vector = np.array([1.0, 0, 0])  # Sun direction
optimal_angles = tracker.compute_tracking_angles(sun_vector)

# Enable power optimization mode
tracker.power_optimization_mode = True
```

### Vibration Suppression

```python
from spacedyn.control import VibrationSuppressor

suppressor = VibrationSuppressor(num_modes=5)

# Compute suppression torques
torques = suppressor.compute_suppression_torques(
    modal_states=modal_displacement,
    modal_velocities=modal_velocity,
    target_states=np.zeros(5)
)
```

---

## Examples

### Example 1: Solar Deployment Simulation

```python
from spacedyn.models import SolarWingConfig, create_simple_solar_satellite
from spacedyn.control import SolarDeploymentController
from spacedyn.mujoco import SolarArrayVisualization

# Create wings
left_wing = SolarWingConfig(
    position=np.array([-1.0, 0, 0]),
    axis="left",
    num_panels=2,
    panel_length=5.0,
    panel_width=2.0,
    efficiency=0.28
)

# Create satellite
satellite = create_simple_solar_satellite(
    body_mass=100.0,
    left_wing=left_wing
)

# Simulate deployment
controller = SolarDeploymentController([left_wing])
controller.start_deployment_sequence()

dt = 0.01
duration = 120
time = np.arange(0, duration, dt)

wing_angle = np.zeros(len(time))
for i, t in enumerate(time):
    torques = controller.compute_deployment_torques(
        [wing_angle[i]], [0.0], [np.zeros(5)], dt
    )
    wing_angle[i+1] = wing_angle[i] + torques[0] * dt

# Visualize
viz = SolarArrayVisualization()
viz.plot_deployment_sequence(
    time, {'left_wing': wing_angle},
    save_path='deployment.png'
)
```

### Example 2: Power Optimization

```python
from spacedyn.models import SolarWingConfig
from spacedyn.mujoco import SolarArrayVisualization

wing = SolarWingConfig(
    num_panels=2,
    panel_length=5.0,
    panel_width=2.0,
    efficiency=0.28,
    deployment_angle=np.pi
)

# Sweep sun angles
sun_angles = np.linspace(0, np.pi, 180)
power = []

for angle in sun_angles:
    # Sun vector at this angle
    sun_vector = np.array([np.cos(angle), np.sin(angle), 0])
    
    # Compute power
    power.append(wing.get_power_output(sun_vector, np.eye(3), np.pi))

# Plot
viz.plot_power_generation(
    sun_angles, np.array(power),
    save_path='power_sweep.png'
)
```

### Example 3: Complete Mission

```python
from spacedyn.mujoco import MissionScenarios, MissionExecutor

# Get scenario
scenario = MissionScenarios.solar_deployment_scenario()

# Create executor
executor = MissionExecutor(scenario)

# Run mission
executor.start()
results = {'time': [], 'phase': [], 'power': []}

while not executor.is_complete():
    executor.step(dt=0.1)
    
    # Record telemetry
    results['time'].append(executor.current_time)
    results['phase'].append(executor.current_phase.name if executor.current_phase else None)
    results['power'].append(executor.get_power())

# Analyze results
print(f"Mission complete in {executor.current_time:.1f} seconds")
print(f"Total phases: {len(results['phase'])}")
```

---

## Troubleshooting

### Common Issues

**1. Solar deployment is too slow**
- Increase `deployment_speed` in `SolarWingConfig`
- Increase `max_torque` in `SolarDeploymentController`

**2. Power generation is too low**
- Check solar panel `efficiency` (should be ~0.28 for modern cells)
- Verify deployment angle (should be near π for maximum power)
- Check sun incidence angle (optimal: 0°, normal to panel)

**3. Vibration during deployment**
- Use `VibrationSuppressor` for active damping
- Reduce deployment speed
- Increase structural stiffness (increase `panel_thickness`)

**4. Base rotation during manipulation**
- Use `ReactionSpaceController` with null space control
- Increase base inertia (add reaction wheels)
- Use slower manipulator movements

**5. Visualization files not saving**
- Check file path permissions
- Ensure matplotlib backend is set correctly
- Use absolute paths for saving

### Performance Tips

1. **Reduce number of modes** for flexible dynamics if simulation is slow
2. **Use larger time steps** for visualization (reduce dt)
3. **Disable visualization** during long simulations
4. **Use pre-computed trajectories** for deployment

### Getting Help

- Check examples in `examples/` directory
- Run tests with `pytest tests/test_solar_array_models.py -v`
- Review API documentation in `API_REFERENCE.md`
- Report issues on GitHub

---

## Reference

### Key Classes

- `SolarWingConfig`: Solar array configuration
- `ManipulatorConfig`: Manipulator arm configuration
- `SolarArraySatellite`: Complete satellite model
- `SolarDeploymentController`: Deployment control
- `SunTrackingController`: Sun tracking control
- `VibrationSuppressor`: Vibration suppression
- `ReactionSpaceController`: Reaction-aware control
- `MissionScenarios`: Predefined mission scenarios
- `MissionExecutor`: Mission execution
- `SolarArrayVisualization`: Visualization tools

### Related Documentation

- [API Reference](../API_REFERENCE.md)
- [MuJoCo Integration](./MUJOCO_INTEGRATION.md)
- [Control Algorithms](./CONTROL_ALGORITHMS.md)
- [Performance Optimization](./PERFORMANCE_OPTIMIZATION.md)
- [Troubleshooting](./TROUBLESHOOTING.md)
