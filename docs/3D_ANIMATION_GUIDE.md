# 3D Animation Guide

## Overview

PySpaceDyn now provides real-time 3D animation capabilities for space robot simulations using MuJoCo's native viewer. This allows you to visualize:

- Solar array deployment sequences
- Manipulator arm movements
- Complete mission scenarios
- Trajectory tracking
- Real-time power and telemetry data

## Installation

Ensure you have the MuJoCo viewer installed:

```bash
pip install mujoco-python-viewer>=0.1.0
```

## Quick Start

### Basic Animation

```python
from spacedyn.models import create_simple_solar_satellite
from spacedyn.mujoco import create_mujoco_model_from_satellite, create_spacecraft_animator

# Create a simple satellite with solar wings
satellite = create_simple_solar_satellite(
    body_mass=100.0,
    has_left_wing=True,
    has_right_wing=True
)
# Note: Wings are 2m x 1m panels attached to body edges at x = +/-0.5m

# Build MuJoCo model
model, data = create_mujoco_model_from_satellite(satellite)

# Create and launch animator
animator = create_spacecraft_animator(model, data, mode="basic")
animator.launch_viewer()

# Animate for 10 seconds
animator.animate_sequence(duration=10.0)

# Close viewer
animator.close()
```

### Solar Deployment Animation

```python
from spacedyn.models import SolarWingConfig, create_simple_solar_satellite
from spacedyn.mujoco import create_mujoco_model_from_satellite, SolarDeploymentAnimator

# Configure wings
left_wing = SolarWingConfig(
    position=np.array([-1.5, 0, 0]),
    axis="left",
    num_panels=3,
    panel_length=4.0,
    deployment_angle=0.0,
    max_deployment_angle=np.pi
)

right_wing = SolarWingConfig(
    position=np.array([1.5, 0, 0]),
    axis="right",
    num_panels=3,
    panel_length=4.0,
    deployment_angle=0.0,
    max_deployment_angle=np.pi
)

# Create satellite
satellite = create_simple_solar_satellite(
    body_mass=150.0,
    left_wing=left_wing,
    right_wing=right_wing
)

# Build model and create animator
model, data = create_mujoco_model_from_satellite(satellite)
animator = SolarDeploymentAnimator(
    model, data,
    wing_indices={'left': [2, 3], 'right': [4, 5]},
    fps=30
)

# Launch viewer and animate
animator.launch_viewer()
animator.animate_deployment(
    duration=15.0,
    left_target=np.pi,
    right_target=np.pi,
    sequential=True,  # Deploy left first, then right
    delay=2.0
)
animator.close()
```

### Mission Animation

```python
from spacedyn.models import SolarWingConfig, ManipulatorConfig, create_space_robot_with_solar_wings
from spacedyn.mujoco import create_mujoco_model_from_satellite, MissionAnimator

# Create space robot
left_wing = SolarWingConfig(...)
right_wing = SolarWingConfig(...)
manipulator = ManipulatorConfig(num_joints=7, ...)

robot = create_space_robot_with_solar_wings(
    body_mass=150.0,
    left_wing=left_wing,
    right_wing=right_wing,
    manipulator=manipulator
)

# Build model
model, data = create_mujoco_model_from_satellite(robot)
animator = MissionAnimator(model, data, fps=30)

# Define phase actions
def phase1_action(data, t, i, n):
    """Phase 1: Initialization"""
    pass

def phase2_action(data, t, i, n):
    """Phase 2: Solar deployment"""
    progress = i / n
    angle = progress * np.pi
    data.qpos[2] = angle  # Left wing
    data.qpos[3] = angle  # Right wing

def phase3_action(data, t, i, n):
    """Phase 3: Manipulator operation"""
    progress = i / n
    data.qpos[4] = 0.5 * np.sin(progress * 2 * np.pi)
    data.qpos[5] = 0.3 * np.cos(progress * 2 * np.pi)

# Add phases
animator.add_phase("Initialization", 10.0, phase1_action)
animator.add_phase("Solar Deployment", 15.0, phase2_action)
animator.add_phase("Manipulator Operation", 10.0, phase3_action)

# Animate mission
animator.launch_viewer()
animator.animate_mission()
animator.close()
```

## Animation Types

### 1. MuJoCoAnimator

Basic animator for general purpose.

**Features**:
- Real-time 3D visualization
- Trajectory visualization
- Overlay system
- Configurable FPS

**Methods**:
- `launch_viewer()` - Launch 3D viewer
- `animate_sequence(duration, control_callback)` - Animate with custom control
- `add_trajectory_point(position)` - Add trajectory point
- `clear_trajectory()` - Clear trajectory
- `update_overlays(**kwargs)` - Update overlay data
- `close()` - Close viewer

### 2. SolarDeploymentAnimator

Specialized for solar array deployment.

**Features**:
- Sequential deployment (left first with delay)
- Simultaneous deployment
- S-curve smooth interpolation
- Configurable deployment angles

**Methods**:
- `animate_deployment(duration, left_target, right_target, sequential, delay)`
  - `duration`: Deployment time [s]
  - `left_target`: Left wing target angle [rad]
  - `right_target`: Right wing target angle [rad]
  - `sequential`: Deploy wings sequentially (True) or simultaneously (False)
  - `delay`: Delay between sequential deployments [s]

### 3. ManipulatorAnimator

Specialized for manipulator arm operations.

**Features**:
- Trajectory following
- Circular motion patterns
- Gripper control support

**Methods**:
- `animate_trajectory(trajectory, duration, gripper_values)`
  - `trajectory`: Joint trajectory (T x num_joints)
  - `duration`: Animation duration [s]
  - `gripper_values`: Optional gripper actuation (T x num_gripper)

- `animate_circular_motion(center, radius, axis, duration, revolutions)`
  - `center`: Circle center position [x, y, z]
  - `radius`: Circle radius [m]
  - `axis`: Rotation axis (0=x, 1=y, 2=z)
  - `duration`: Animation duration [s]
  - `revolutions`: Number of rotations

### 4. MissionAnimator

Complete mission animation with multiple phases.

**Features**:
- Multi-phase mission definition
- Phase-specific actions
- Control and telemetry callbacks
- Progress tracking

**Methods**:
- `add_phase(name, duration, action)` - Add mission phase
- `animate_mission(control_callback, telemetry_callback)` - Animate complete mission

## Viewer Controls

Once the viewer is launched, you can:

- **Mouse drag**: Rotate camera
- **Scroll wheel**: Zoom in/out
- **Shift + drag**: Pan camera
- **Space**: Pause/resume
- **Tab**: Cycle through camera views
- **Esc**: Exit viewer

## Running Demos

### Interactive Demo

```bash
source venv/bin/activate
python examples/29_3d_animation_demo.py
```

This will show a menu with 4 demo options:
1. Basic Animation
2. Solar Deployment
3. Mission Animation
4. Trajectory Animation

Or select "0" to run all demos sequentially.

### Specific Demo

```bash
# Run only solar deployment demo
python -c "
from examples import 29_3d_animation_demo as demo
demo.demo_solar_deployment()
"
```

## Tips and Best Practices

### 1. Choose Appropriate FPS

```python
# For smooth visualization
animator = MissionAnimator(model, data, fps=60)

# For real-time simulation
animator = MissionAnimator(model, data, fps=30)

# For faster playback (non-real-time)
animator = MissionAnimator(model, data, fps=120)
```

### 2. Use Control Callbacks

```python
def control_callback(data, time, phase):
    """Compute control inputs based on state."""
    # Example: PD control for attitude
    target_quat = np.array([1.0, 0, 0, 0])
    current_quat = data.qpos[3:7]
    error = quaternion_error(target_quat, current_quat)
    control = Kp * error
    return control

animator.animate_mission(control_callback=control_callback)
```

### 3. Log Telemetry

```python
telemetry = {'time': [], 'phase': [], 'power': []}

def telemetry_callback(data, time, phase):
    """Log telemetry data."""
    telemetry['time'].append(time)
    telemetry['phase'].append(phase)
    telemetry['power'].append(compute_power(data))

animator.animate_mission(telemetry_callback=telemetry_callback)

# Process telemetry after animation
import matplotlib.pyplot as plt
plt.plot(telemetry['time'], telemetry['power'])
plt.show()
```

### 4. Trajectory Visualization

```python
# Add trajectory points during animation
for i in range(num_frames):
    position = data.qpos[:3]  # Get body position
    animator.add_trajectory_point(position)
    animator.step_animation()

# Trajectory is automatically visualized in the viewer
```

### 5. Phase Progress Tracking

```python
animator.current_phase  # Current phase index
animator.mission_phase  # Current phase name
animator.deployment_progress  # Deployment progress (0-1)
```

## Troubleshooting

### Viewer Not Launching

**Error**: `MuJoCo viewer not available`

**Solution**: Install MuJoCo viewer
```bash
pip install mujoco-python-viewer>=0.1.0
```

### Animation Running Too Fast/Slow

**Solution**: Adjust FPS setting
```python
# Slower
animator = MissionAnimator(model, data, fps=15)

# Faster
animator = MissionAnimator(model, data, fps=60)
```

### Viewer Window Closing Immediately

**Possible Causes**:
- No OpenGL support
- Headless environment
- Display issues

**Solutions**:
1. Use X11 forwarding on remote servers
2. Use a VNC/remote desktop
3. Record video instead of live viewing (if supported)

### Joint Indices Not Found

**Error**: Wing or manipulator joints not identified

**Solution**: Check joint names and manually specify indices
```python
# Print all joint names
for i, name in enumerate(model.joint_names):
    print(f"{i}: {name}")

# Manually specify indices
animator = SolarDeploymentAnimator(
    model, data,
    wing_indices={'left': [2, 3], 'right': [4, 5]}
)
```

## Examples Reference

### Example 24: Solar Satellite Demo
Basic satellite modeling and analysis

### Example 25: Solar Flexible Dynamics
Modal analysis and vibration suppression

### Example 26: Solar Power Tracking
Sun tracking and power optimization

### Example 27: Robot with Solar Wings
Space robot simulation

### Example 28: Complete Spacecraft Mission
Integrated mission simulation

### Example 29: 3D Animation Demo
Real-time 3D animation demonstrations

## API Reference

See [API Reference](../API_REFERENCE.md) for complete API documentation.

## Related Documentation

- [MuJoCo Integration](./MUJOCO_INTEGRATION.md)
- [Space Robot Guide](./SPACE_ROBOT_GUIDE.md)
- [Control Algorithms](./CONTROL_ALGORITHMS.md)
