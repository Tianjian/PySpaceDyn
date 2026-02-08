# Troubleshooting Guide

This guide helps you diagnose and resolve common issues when using PySpaceDyn, especially with MuJoCo integration.

## Table of Contents

- [Installation Issues](#installation-issues)
- [Model Building Issues](#model-building-issues)
- [Simulation Issues](#simulation-issues)
- [Sensor Issues](#sensor-issues)
- [Actuator Issues](#actuator-issues)
- [Performance Issues](#performance-issues)
- [Visualization Issues](#visualization-issues)
- [Getting Help](#getting-help)

---

## Installation Issues

### MuJoCo Not Found

**Error Message:**
```
ImportError: MuJoCo is not installed. Install it with: pip install mujoco
```

**Cause:** MuJoCo is not installed or not in Python path.

**Solutions:**

1. Install MuJoCo:
```bash
pip install mujoco>=3.0.0
```

2. Verify installation:
```bash
python -c "import mujoco; print(mujoco.__version__)"
```

3. Check Python path:
```bash
python -c "import sys; print('\n'.join(sys.path))"
```

---

### OpenGL Issues

**Error Message:**
```
GLFW error: X11: Failed to initialize display
```

**Cause:** OpenGL drivers not installed or incompatible.

**Solutions:**

1. Install OpenGL drivers (Linux):
```bash
sudo apt-get install libglfw3 libgl1-mesa-dev
```

2. Run without visualization:
```python
# Use physics-only mode
mujoco.mj_forward(model, data)
# instead of
mujoco.mj_step(model, data)
```

3. Set display environment:
```bash
export DISPLAY=:0
```

---

### Dependency Conflicts

**Error Message:**
```
ERROR: pip's dependency resolver does not currently take into account all the packages that are installed.
```

**Cause:** Version conflicts between packages.

**Solutions:**

1. Create a fresh virtual environment:
```bash
python -m venv fresh_env
source fresh_env/bin/activate
pip install -r requirements.txt
```

2. Use pip-check:
```bash
pip install pip-check
pip-check
```

3. Force reinstall conflicting packages:
```bash
pip install --force-reinstall <package-name>
```

---

## Model Building Issues

### Invalid Parameters

**Error Message:**
```
ValueError: Mass must be positive, got -5.0
```

**Cause:** Invalid parameter values in ModelParameters.

**Solutions:**

1. Check mass values:
```python
if base.mass <= 0:
    raise ValueError("Mass must be positive")
```

2. Check inertia matrices:
```python
# Must be symmetric
assert np.allclose(inertia, inertia.T)

# Must be positive definite
eigvals = np.linalg.eigvals(inertia)
assert np.all(eigvals > 0)
```

3. Check joint limits:
```python
assert limits[0] <= limits[1], "Lower limit must be <= upper limit"
```

---

### XML Parse Errors

**Error Message:**
```
ValueError: XML Error: World body cannot have joints
```

**Cause:** Invalid MuJoCo XML structure.

**Solutions:**

1. Check joint placement:
```python
# Joints cannot be on the world body
# Only child bodies can have joints
```

2. Validate ModelParameters:
```python
params = ModelParameters(
    num_links=1,
    base_params=base,
    link_params=[link],
    joint_params=[joint],
    connectivity=np.array([-1]),  # -1 means connected to base
    end_effectors=[0]
)
```

3. Check joint type:
```python
# Only 'R' (revolute) or 'P' (prismatic) supported
assert joint.joint_type in ['R', 'P']
```

---

### Missing Attributes

**Error Message:**
```
AttributeError: 'ModelParameters' object has no attribute 'base_mass'
```

**Cause:** Incorrect attribute name.

**Solutions:**

1. Use correct attribute names:
```python
# Correct
lp.base_params.mass

# Incorrect
lp.base_mass
```

2. Check ModelParameters structure:
```python
from spacedyn.models import ModelParameters

params = ModelParameters(...)
print(dir(params))  # List all attributes
```

---

## Simulation Issues

### Numerical Instability

**Symptoms:**
- Simulation diverges (positions/velocities explode)
- NaN values in state
- Crash or freeze

**Causes:**
- Time step too large
- Stiff dynamics
- Singular configurations

**Solutions:**

1. Reduce time step:
```python
# Try smaller time step
model.opt.timestep = 0.0001  # From 0.001
```

2. Add damping:
```python
# Add damping to joints
model.dof_damping = np.array([0.1, 0.1])
```

3. Check for singularities:
```python
# Avoid singular configurations
det = np.linalg.det(inertia_matrix)
if abs(det) < 1e-6:
    print("Warning: Near singularity")
```

4. Use implicit integration:
```python
# MuJoCo uses implicit Euler by default
# Can try explicit if needed
model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
```

---

### Simulation Running Slowly

**Symptoms:**
- Real-time factor < 1.0
- Long simulation times

**Causes:**
- Too many contacts
- Small time step
- Complex geometry

**Solutions:**

1. Reduce contacts:
```python
# Disable contacts if not needed
model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
```

2. Increase time step:
```python
# Use larger time step if dynamics allow
model.opt.timestep = 0.01  # From 0.001
```

3. Simplify geometry:
```python
# Use simple shapes instead of meshes
# (box, sphere, cylinder)
```

4. Reduce solver iterations:
```python
model.opt.iterations = 10  # From default 50
model.opt.ls_iterations = 5  # From default 100
```

---

### State Synchronization Errors

**Error Message:**
```
ValueError: Shape mismatch: expected (7,), got (6,)
```

**Cause:** State dimension mismatch.

**Solutions:**

1. Check state dimensions:
```python
state = sim.get_state()
print(f"base_position: {state.base_position.shape}")
print(f"base_orientation: {state.base_orientation.shape}")
```

2. Ensure correct initialization:
```python
state = SpaceDynState(
    base_position=np.zeros(3),
    base_orientation=np.eye(3),
    base_velocity=np.zeros(3),
    base_angular_velocity=np.zeros(3),
    joint_angles=np.zeros(num_joints),
    joint_velocities=np.zeros(num_joints)
)
```

---

## Sensor Issues

### Sensor Not Measuring

**Symptoms:**
- Sensor returns zeros
- Sensor returns NaN

**Solutions:**

1. Check sensor initialization:
```python
gyro = Gyroscope("gyro", noise_std=0.001)
print(f"Initialized: {gyro.name}")
```

2. Verify input data:
```python
# Check angular velocity shape
assert omega.shape == (3,)

# Check quaternion normalized
assert np.allclose(np.linalg.norm(quat), 1.0)
```

3. Check for valid state:
```python
state = sim.get_state()
print(f"Angular velocity: {state.base_angular_velocity}")
print(f"Quaternion: {state.base_quaternion}")
```

---

### Sensor Noise Too High

**Symptoms:**
- Measurements very noisy
- Poor control performance

**Solutions:**

1. Reduce noise level:
```python
gyro = Gyroscope("gyro", noise_std=0.0001)  # From 0.001
```

2. Apply filtering:
```python
# Moving average filter
window = 10
filtered = np.convolve(measurements, np.ones(window)/window, mode='same')
```

3. Use sensor fusion:
```python
# Combine multiple sensors
alpha = 0.98  # High-pass for gyro
quat_est = (1-alpha) * quat_gyro + alpha * quat_star
```

---

### Incorrect Sensor Output

**Symptoms:**
- Sensor output seems wrong
- Units don't match

**Solutions:**

1. Check units:
```python
# Gyroscope: rad/s
# Accelerometer: m/s²
# Magnetometer: µT (micro-tesla)
# Star sensor: quaternion (dimensionless)
```

2. Check frame transformations:
```python
# Sensors typically output in body frame
# Check if you need inertial frame output
```

3. Verify sensor calibration:
```python
# Add calibration if needed
measured = sensor.measure(...)
calibrated = (measured - offset) * scale
```

---

## Actuator Issues

### Actuator Saturated

**Symptoms:**
- Actuator not responding to commands
- Control performance poor

**Solutions:**

1. Check saturation status:
```python
rw = ReactionWheel(...)
if abs(rw.angular_velocity) > rw.max_speed:
    print("Reaction wheel saturated!")
```

2. Adjust command:
```python
# Limit command to avoid saturation
command = np.clip(command, -max_torque, max_torque)
```

3. Use desaturation:
```python
# For reaction wheels
rw.desaturate(max_speed=5000.0, desat_torque=0.01)
```

---

### Actuator Not Responding

**Symptoms:**
- Actuator output is zero
- No torque generated

**Solutions:**

1. Check actuator initialization:
```python
rw = ReactionWheel("rw_x", axis=np.array([1, 0, 0]))
print(f"Axis: {rw.axis}")
```

2. Verify command format:
```python
# Command should be scalar for single actuator
command = 0.5  # Nm

# Or vector for multiple actuators
command = np.array([0.5, 0.3, 0.2])
```

3. Check integration:
```python
# Make sure dt is not zero
output_torque = rw.update(command, dt)
assert dt > 0
```

---

### Fuel Depleted

**Symptoms:**
- Thruster not producing force
- `is_empty` flag true

**Solutions:**

1. Check fuel level:
```python
thruster = Thruster(...)
print(f"Fuel remaining: {thruster.fuel_mass} kg")
print(f"Is empty: {thruster.is_empty}")
```

2. Refuel if needed:
```python
thruster.fuel_mass = 10.0  # kg
```

3. Monitor fuel during simulation:
```python
if thruster.fuel_mass < 1.0:
    print("Warning: Low fuel!")
    # Switch to backup control mode
```

---

## Performance Issues

### High Memory Usage

**Symptoms:**
- Out of memory errors
- Slow garbage collection

**Solutions:**

1. Reduce data recording:
```python
# Record subset of steps
recording_interval = 10
if i % recording_interval == 0:
    data.append(state)
```

2. Clear large objects:
```python
del large_array
import gc
gc.collect()
```

3. Use generators:
```python
def generate_data():
    for i in range(n):
        yield process(i)
```

---

### Slow Execution

**Symptoms:**
- Simulation takes long time
- Poor real-time performance

**Solutions:**

1. Profile the code:
```python
import cProfile
cProfile.run('run_simulation()', 'profile.stats')
```

2. Use vectorized operations:
```python
# Vectorized
result = data * 2 + 1

# Not vectorized
result = [x * 2 + 1 for x in data]
```

3. Optimize MuJoCo:
```python
# Reduce solver iterations
model.opt.iterations = 10

# Disable unused features
model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
```

---

## Visualization Issues

### Viewer Not Launching

**Error Message:**
```
GLFW error: X11: Failed to initialize display
```

**Solutions:**

1. Check display:
```bash
echo $DISPLAY
# Should not be empty
```

2. Set display:
```bash
export DISPLAY=:0
```

3. Use headless mode:
```python
# Don't use viewer
for i in range(n_steps):
    sim.step()
    # Save data instead
```

---

### Visualization Artifacts

**Symptoms:**
- Flickering
- Geometry not rendering
- Wrong colors

**Solutions:**

1. Update graphics drivers:
```bash
sudo apt-get update
sudo apt-get upgrade
```

2. Check MuJoCo options:
```python
model.opt.gravity = np.array([0, 0, -9.81])
model.opt.timestep = 0.001
```

3. Verify model geometry:
```python
# Check for negative sizes
# Check for zero masses
# Check for degenerate inertia matrices
```

---

## Getting Help

### Debug Mode

Enable verbose output:
```python
import logging
logging.basicConfig(level=logging.DEBUG)

# Or for MuJoCo
model.opt.verbose = 1
```

### Check Version Information

```python
import spacedyn
import mujoco
import numpy as np

print(f"PySpaceDyn: {spacedyn.__version__}")
print(f"MuJoCo: {mujoco.__version__}")
print(f"NumPy: {np.__version__}")
print(f"Python: {sys.version}")
```

### Create Minimal Reproducible Example

When reporting issues, provide:
1. Code snippet that reproduces the issue
2. Expected behavior
3. Actual behavior
4. Error messages (full traceback)
5. System information (OS, Python version, package versions)

### Example Bug Report

```markdown
## Issue: Simulation Diverges with Certain Parameters

### Description
Simulation diverges when using ModelParameters with specific mass values.

### Code
```python
params = ModelParameters(
    num_links=1,
    base_params=LinkParameters(mass=0.001, ...),
    ...
)
model, data = create_mujoco_model_from_parameters(params)
sim = MujocoSimulator(model, data)
for i in range(100):
    sim.step()
```

### Expected
Simulation runs stably for 100 steps.

### Actual
After ~20 steps, velocities become NaN.

### System
- OS: Ubuntu 22.04
- Python: 3.10
- PySpaceDyn: 0.1.0
- MuJoCo: 3.0.0
```

### Where to Get Help

1. **Documentation**: Check this guide and API reference
2. **Examples**: Look at example scripts for patterns
3. **GitHub Issues**: Search existing issues or create new one
4. **Discussions**: Use GitHub Discussions for questions
5. **Code Reviews**: Review source code for implementation details

---

## Common Patterns and Solutions

### Pattern 1: Simulation Diverges

**Solution:** Reduce time step, add damping, check for singularities

### Pattern 2: Sensor Noise Too High

**Solution:** Reduce noise_std, apply filtering, use sensor fusion

### Pattern 3: Actuator Saturated

**Solution:** Check limits, adjust gains, implement desaturation

### Pattern 4: Poor Real-Time Performance

**Solution:** Increase time step, reduce contacts, optimize code

### Pattern 5: Memory Issues

**Solution:** Reduce recording, clear objects, use generators

---

## Additional Resources

- [API Reference](API_REFERENCE.md)
- [MuJoCo Integration Guide](MUJOCO_INTEGRATION.md)
- [Performance Optimization Guide](PERFORMANCE_OPTIMIZATION.md)
- [GitHub Issues](https://github.com/yourusername/PySpaceDyn/issues)
- [MuJoCo Documentation](https://mujoco.readthedocs.io/)
