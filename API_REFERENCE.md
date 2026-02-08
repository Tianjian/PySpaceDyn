# PySpaceDyn API Reference

This document provides detailed API documentation for the PySpaceDyn library.

## Table of Contents

1. [Data Models](#data-models)
2. [Coordinate Transformations](#coordinate-transformations)
3. [Kinematics](#kinematics)
4. [Dynamics](#dynamics)
5. [Control](#control)
6. [Visualization](#visualization)

---

## Data Models

### ModelParameters

Complete model parameters for a multi-body space robot system.

```python
from spacedyn.models import ModelParameters
```

**Attributes:**
- `num_links` (int): Number of links in the system
- `num_joints` (int): Number of joints
- `link_params` (List[LinkParameters]): Parameters for each link
- `joint_params` (List[JointParameters]): Parameters for each joint
- `connectivity` (np.ndarray): Connectivity matrix (BB)
- `end_effectors` (List[int]): Indices of end effectors
- `base_params` (LinkParameters): Base (spacecraft) parameters

**Methods:**
- `to_dict()`: Convert to dictionary
- `from_dict(data)`: Create from dictionary
- `save(filename)`: Save to JSON file
- `load(filename)`: Load from JSON file

### SpaceDynState

State variables for the multi-body system.

```python
from spacedyn.models import SpaceDynState
```

**Attributes:**

**Base State:**
- `base_position` (np.ndarray): Position of base [x, y, z] in meters
- `base_orientation` (np.ndarray): Direction cosine matrix (3x3)
- `base_velocity` (np.ndarray): Linear velocity [vx, vy, vz] in m/s
- `base_angular_velocity` (np.ndarray): Angular velocity [wx, wy, wz] in rad/s
- `base_quaternion` (np.ndarray): Quaternion [q0, q1, q2, q3]

**Joint State:**
- `joint_angles` (np.ndarray): Joint positions [rad]
- `joint_velocities` (np.ndarray): Joint velocities [rad/s]
- `joint_accelerations` (np.ndarray): Joint accelerations [rad/s²]

**Link State:**
- `link_positions` (List[np.ndarray]): Position of each link center of mass
- `link_velocities` (List[np.ndarray]): Linear velocity of each link
- `link_angular_velocities` (List[np.ndarray]): Angular velocity of each link
- `transform_matrices` (List[np.ndarray]): Transformation matrices for each link

**Forces and Torques:**
- `base_force` (np.ndarray): External force on base [N]
- `base_torque` (np.ndarray): External torque on base [Nm]
- `joint_torques` (np.ndarray): Joint actuator torques [Nm]
- `external_forces` (List[np.ndarray]): External forces on each link
- `external_torques` (List[np.ndarray]): External torques on each link

**Methods:**
- `initialize(num_links, num_joints)`: Initialize state arrays
- `copy()`: Create a deep copy of the state
- `to_dict()`: Convert to dictionary
- `from_dict(data)`: Create from dictionary

---

## Coordinate Transformations

### CoordinateTransforms

Static methods for coordinate system transformations.

```python
from spacedyn.dynamics import CoordinateTransforms
```

#### calc_aa(lp, sv)

Compute coordinate transformation matrices for all links.

**Parameters:**
- `lp` (ModelParameters): Model parameters
- `sv` (SpaceDynState): System state

**Returns:**
- `sv` (SpaceDynState): Updated state with transformation matrices

#### rpy2dc(rpy)

Convert Roll-Pitch-Yaw angles to direction cosine matrix.

**Parameters:**
- `rpy` (np.ndarray): [roll, pitch, yaw] in radians

**Returns:**
- `dc` (np.ndarray): 3x3 direction cosine matrix

#### dc2rpy(dc)

Convert direction cosine matrix to Roll-Pitch-Yaw angles.

**Parameters:**
- `dc` (np.ndarray): 3x3 direction cosine matrix

**Returns:**
- `rpy` (np.ndarray): [roll, pitch, yaw] in radians

#### qtn2dc(qtn)

Convert quaternion to direction cosine matrix.

**Parameters:**
- `qtn` (np.ndarray): Quaternion [q0, q1, q2, q3]

**Returns:**
- `dc` (np.ndarray): 3x3 direction cosine matrix

#### dc2qtn(dc)

Convert direction cosine matrix to quaternion.

**Parameters:**
- `dc` (np.ndarray): 3x3 direction cosine matrix

**Returns:**
- `qtn` (np.ndarray): Quaternion [q0, q1, q2, q3]

#### w2dQtn(w, qtn)

Compute quaternion derivative from angular velocity.

**Parameters:**
- `w` (np.ndarray): Angular velocity vector [wx, wy, wz]
- `qtn` (np.ndarray): Quaternion [q0, q1, q2, q3]

**Returns:**
- `dqtn` (np.ndarray): Quaternion derivative [dq0/dt, dq1/dt, dq2/dt, dq3/dt]

#### normalize_quaternion(qtn)

Normalize a quaternion to unit length.

**Parameters:**
- `qtn` (np.ndarray): Quaternion [q0, q1, q2, q3]

**Returns:**
- `qtn_normalized` (np.ndarray): Normalized quaternion

#### quat_conjugate(qtn)

Compute quaternion conjugate.

**Parameters:**
- `qtn` (np.ndarray): Quaternion [q0, q1, q2, q3]

**Returns:**
- `qtn_conj` (np.ndarray): Conjugate quaternion

#### quat_multiply(q1, q2)

Multiply two quaternions.

**Parameters:**
- `q1` (np.ndarray): First quaternion
- `q2` (np.ndarray): Second quaternion

**Returns:**
- `q_product` (np.ndarray): Product quaternion q1 * q2

---

## Kinematics

### Kinematics

Static methods for kinematic computations.

```python
from spacedyn.dynamics import Kinematics
```

#### calc_pos(lp, sv)

Compute position vectors for all links.

**Parameters:**
- `lp` (ModelParameters): Model parameters
- `sv` (SpaceDynState): System state

**Returns:**
- `sv` (SpaceDynState): Updated state with link positions

#### calc_vel(lp, sv)

Compute velocity vectors for all links.

**Parameters:**
- `lp` (ModelParameters): Model parameters
- `sv` (SpaceDynState): System state

**Returns:**
- `sv` (SpaceDynState): Updated state with link velocities

#### f_kin_e(lp, sv, ee_index)

Forward kinematics to compute end effector pose.

**Parameters:**
- `lp` (ModelParameters): Model parameters
- `sv` (SpaceDynState): System state
- `ee_index` (int): Index of end effector link

**Returns:**
- `position` (np.ndarray): End effector position [x, y, z] in meters
- `orientation` (np.ndarray): End effector orientation (3x3 DCM)

#### calc_je(lp, sv, ee_index)

Compute Jacobian matrix for a given link.

**Parameters:**
- `lp` (ModelParameters): Model parameters
- `sv` (SpaceDynState): System state
- `ee_index` (int): Index of link

**Returns:**
- `J_v` (np.ndarray): Translational Jacobian (3 x num_joints)
- `J_w` (np.ndarray): Rotational Jacobian (3 x num_joints)

#### i_kine(lp, sv, target_pos, target_ori, ee_index, max_iter, tol, damping)

Inverse kinematics using damped least squares method.

**Parameters:**
- `lp` (ModelParameters): Model parameters
- `sv` (SpaceDynState): System state with initial guess
- `target_pos` (np.ndarray): Target position [x, y, z] in meters
- `target_ori` (np.ndarray): Target orientation (3x3 DCM)
- `ee_index` (int): Index of end effector link
- `max_iter` (int): Maximum iterations (default: 100)
- `tol` (float): Convergence tolerance in meters (default: 1e-4)
- `damping` (float): Damping factor for DLS (default: 0.01)

**Returns:**
- `q_solution` (np.ndarray): Joint angles that achieve target pose

---

## Dynamics

### Dynamics

Static methods for dynamic computations.

```python
from spacedyn.dynamics import Dynamics
```

#### calc_hh(lp, sv)

Compute system inertia matrix.

**Parameters:**
- `lp` (ModelParameters): Model parameters
- `sv` (SpaceDynState): System state

**Returns:**
- `HH` (np.ndarray): (6 + num_joints) x (6 + num_joints) inertia matrix

#### r_ne(lp, sv)

Recursive Newton-Euler inverse dynamics.

Computes forces and torques required to achieve specified accelerations.

**Parameters:**
- `lp` (ModelParameters): Model parameters
- `sv` (SpaceDynState): System state with accelerations

**Returns:**
- `F0` (np.ndarray): Base reaction force [Fx, Fy, Fz] in N
- `T0` (np.ndarray): Base reaction torque [Tx, Ty, Tz] in Nm
- `tau` (np.ndarray): Joint torques [Nm]

#### f_dyn(lp, sv, gravity)

Forward dynamics computation.

Computes accelerations from given forces/torques.

**Parameters:**
- `lp` (ModelParameters): Model parameters
- `sv` (SpaceDynState): System state with forces/torques
- `gravity` (np.ndarray): Gravity vector [gx, gy, gz] in m/s²

**Returns:**
- `sv` (SpaceDynState): Updated state with accelerations

#### f_dyn_rk(lp, sv, dt, gravity)

Forward dynamics with 4th-order Runge-Kutta integration.

**Parameters:**
- `lp` (ModelParameters): Model parameters
- `sv` (SpaceDynState): System state
- `dt` (float): Time step in seconds
- `gravity` (np.ndarray): Gravity vector [gx, gy, gz] in m/s²

**Returns:**
- `sv` (SpaceDynState): Updated state after integration

#### int_eu(sv, dt)

Euler integration.

**Parameters:**
- `sv` (SpaceDynState): System state with velocities/accelerations
- `dt` (float): Time step in seconds

**Returns:**
- `sv` (SpaceDynState): Updated state

#### int_sr(lp, sv, dt, gravity)

4th-order Runge-Kutta integration.

**Parameters:**
- `lp` (ModelParameters): Model parameters
- `sv` (SpaceDynState): System state
- `dt` (float): Time step in seconds
- `gravity` (np.ndarray): Gravity vector [gx, gy, gz] in m/s²

**Returns:**
- `sv` (SpaceDynState): Updated state

---

## Control

### PIDController

Proportional-Integral-Derivative controller.

```python
from spacedyn.control import PIDController

pid = PIDController(kp=1.0, ki=0.1, kd=0.01, output_limits=(-100, 100))
```

**Constructor Parameters:**
- `kp` (float): Proportional gain
- `ki` (float): Integral gain (default: 0.0)
- `kd` (float): Derivative gain (default: 0.0)
- `output_limits` (Optional[Tuple[float, float]]): Output limits (min, max)

**Methods:**
- `control(error, error_dot=None, dt=None)`: Compute control output
  - `error` (np.ndarray): Error vector
  - `error_dot` (Optional[np.ndarray]): Error derivative
  - `dt` (Optional[float]): Time step for numerical integration/differentiation
  - Returns: `np.ndarray` control output
- `reset()`: Reset controller state (integral and prev_error)

### PDController

Proportional-Derivative controller (simpler PID).

```python
from spacedyn.control import PDController

pd = PDController(kp=1.0, kd=0.5, output_limits=(-10, 10))
```

**Constructor Parameters:**
- `kp` (float): Proportional gain
- `kd` (float): Derivative gain (default: 0.0)
- `output_limits` (Optional[Tuple[float, float]]): Output limits

**Methods:**
- Same as PIDController

### LQRController

Linear Quadratic Regulator for optimal control.

```python
from spacedyn.control import LQRController

A = np.array([[0, 1], [-1, 0]])
B = np.array([[0], [1]])
Q = np.eye(2)
R = np.eye(1)

lqr = LQRController(A, B, Q, R)
```

**Constructor Parameters:**
- `A` (np.ndarray): State matrix (n x n)
- `B` (np.ndarray): Control matrix (n x m)
- `Q` (np.ndarray): State cost matrix (n x n), positive semi-definite
- `R` (np.ndarray): Control cost matrix (m x m), positive definite

**Methods:**
- `control(state, target_state=None)`: Compute optimal control
  - `state` (np.ndarray): Current state vector
  - `target_state` (Optional[np.ndarray]): Target state (default: zero)
  - Returns: `np.ndarray` control input
- `get_cost(state)`: Compute quadratic cost x^T P x

### FeedforwardController

Feedforward controller using system model.

```python
from spacedyn.control import FeedforwardController

def model(state):
    return np.array([1.0])

ff = FeedforwardController(model, use_inverse_dynamics=False)
```

**Constructor Parameters:**
- `forward_model` (Callable): Function that computes system dynamics
- `use_inverse_dynamics` (bool): Whether to use inverse dynamics (default: False)

**Methods:**
- `control(state, desired_acceleration)`: Compute feedforward control

### CascadeController

Cascade controller for nested control loops.

```python
from spacedyn.control import CascadeController
from spacedyn.control import PIDController

outer = PIDController(kp=1.0, ki=0.1, kd=0.01)
inner = PIDController(kp=5.0, ki=0.5, kd=0.1)

cascade = CascadeController(outer, inner)
```

**Constructor Parameters:**
- `outer_controller`: Outer loop controller (e.g., position)
- `inner_controller`: Inner loop controller (e.g., velocity)

**Methods:**
- `control(outer_error, inner_error, dt=None)`: Compute cascade control
  - `outer_error` (np.ndarray): Outer loop error
  - `inner_error` (np.ndarray): Inner loop error
  - `dt` (Optional[float]): Time step
  - Returns: `np.ndarray` control output
- `reset()`: Reset both controllers

---

## Visualization

### Plotting Functions

```python
from spacedyn.utils import plot_trajectory, plot_attitude, plot_joint_angles, plot_energy
```

#### plot_trajectory(time, positions, labels=None, title=None, save_path=None)

Plot position trajectory over time.

**Parameters:**
- `time` (np.ndarray): Time array
- `positions` (np.ndarray): Position array (n x 3) or list of position arrays
- `labels` (Optional[List[str]]): Labels for each trajectory
- `title` (Optional[str]): Plot title
- `save_path` (Optional[str]): Path to save plot

#### plot_attitude(time, orientations, labels=None, title=None, save_path=None)

Plot attitude (RPY angles) over time.

**Parameters:**
- `time` (np.ndarray): Time array
- `orientations` (np.ndarray): Orientation array (n x 3 x 3) or RPY angles
- `labels` (Optional[List[str]]): Labels
- `title` (Optional[str]): Plot title
- `save_path` (Optional[str]): Path to save plot

#### plot_joint_angles(time, joint_angles, labels=None, title=None, save_path=None)

Plot joint angles over time.

**Parameters:**
- `time` (np.ndarray): Time array
- `joint_angles` (np.ndarray): Joint angle array (n x num_joints)
- `labels` (Optional[List[str]]): Labels for each joint
- `title` (Optional[str]): Plot title
- `save_path` (Optional[str]): Path to save plot

#### plot_energy(time, kinetic_energy, potential_energy=None, title=None, save_path=None)

Plot energy over time.

**Parameters:**
- `time` (np.ndarray): Time array
- `kinetic_energy` (np.ndarray): Kinetic energy array
- `potential_energy` (Optional[np.ndarray]): Potential energy array
- `title` (Optional[str]): Plot title
- `save_path` (Optional[str]): Path to save plot

#### plot_phase_portrait(q, qd, labels=None, title=None, save_path=None)

Plot phase portrait (angle vs velocity).

**Parameters:**
- `q` (np.ndarray): Position array
- `qd` (np.ndarray): Velocity array
- `labels` (Optional[List[str]]): Labels
- `title` (Optional[str]): Plot title
- `save_path` (Optional[str]): Path to save plot

#### plot_state_comparison(time_array, states_dict, title=None, save_path=None)

Plot comparison of multiple state trajectories.

**Parameters:**
- `time_array` (np.ndarray): Time array
- `states_dict` (dict): Dictionary of state arrays
- `title` (Optional[str]): Plot title
- `save_path` (Optional[str]): Path to save plot

#### animate_simulation(lp, state_history, dt, save_path=None, fps=30)

Create animation of simulation.

**Parameters:**
- `lp` (ModelParameters): Model parameters
- `state_history` (List[SpaceDynState]): List of states over time
- `dt` (float): Time step
- `save_path` (Optional[str]): Path to save animation (e.g., 'animation.gif')
- `fps` (int): Frames per second (default: 30)

---

## Helper Functions

### Model Creation

```python
from spacedyn.models import create_simple_2link_model, create_free_flying_robot
```

#### create_simple_2link_model()

Create a simple 2-link manipulator model.

**Returns:**
- `lp` (ModelParameters): Model parameters for 2-link robot

#### create_free_flying_robot(num_links=3)

Create a free-flying space robot model.

**Parameters:**
- `num_links` (int): Number of manipulator links (default: 3)

**Returns:**
- `lp` (ModelParameters): Model parameters for free-flying robot

---

## Usage Examples

### Basic Simulation

```python
from spacedyn import ModelParameters, SpaceDynState, Dynamics
from spacedyn.models import create_simple_2link_model
import numpy as np

# Create model
lp = create_simple_2link_model()

# Initialize state
sv = SpaceDynState()
sv.initialize(lp.num_links, lp.num_joints)
sv.base_position = np.array([0.0, 0.0, 0.0])
sv.joint_angles = np.array([0.5, 0.3])
sv.joint_torques = np.array([1.0, -0.5])

# Simulate
dt = 0.001
gravity = np.array([0.0, 0.0, 0.0])
for _ in range(1000):
    sv = Dynamics.f_dyn_rk(lp, sv, dt, gravity)
```

### PID Control

```python
from spacedyn.control import PIDController

# Create controller
pid = PIDController(kp=10.0, ki=2.0, kd=1.0, output_limits=(-100, 100))

# Control loop
target = np.array([1.0, 0.5])
for step in range(1000):
    error = target - sv.joint_angles
    torque = pid.control(error, dt=dt)
    sv.joint_torques = torque
    sv = Dynamics.f_dyn_rk(lp, sv, dt, gravity)
```

### Forward Kinematics

```python
from spacedyn.dynamics import Kinematics, CoordinateTransforms

# Compute kinematics
sv = CoordinateTransforms.calc_aa(lp, sv)
sv = Kinematics.calc_pos(lp, sv)

# Get end effector pose
pos, ori = Kinematics.f_kin_e(lp, sv, ee_index=lp.num_links-1)
print(f"End effector position: {pos}")
print(f"End effector orientation:\n{ori}")
```

---

## Notes

1. **Coordinate Systems**: All calculations use the inertial frame as reference.
2. **Units**: SI units are used throughout (meters, kilograms, seconds, radians, Newtons, Newton-meters).
3. **State Management**: Always call `initialize()` after creating a `SpaceDynState` object.
4. **Integration**: `f_dyn_rk()` is recommended over `f_dyn()` + `int_eu()` for better accuracy.
5. **Zero Gravity**: For space applications, set `gravity = np.array([0.0, 0.0, 0.0])`.

---

**Last Updated**: 2026年2月8日
