# Control Algorithms in PySpaceDyn

This document provides a comprehensive guide to control algorithms available in PySpaceDyn.

## Overview

PySpaceDyn provides a rich collection of control algorithms ranging from classical PID control to advanced adaptive and robust controllers. These controllers are designed for spacecraft and space robot applications.

---

## Classical Controllers

### PID Controller

The Proportional-Integral-Derivative (PID) controller is the most widely used controller in practice.

#### Usage

```python
from spacedyn.control import PIDController

# Create PID controller
pid = PIDController(kp=2.0, ki=0.1, kd=0.5, output_limits=(-10, 10))

# Compute control
error = target - current
control = pid.control(error, dt=0.01)
```

#### Parameters

- `kp`: Proportional gain - responds to current error
- `ki`: Integral gain - accumulates past errors to eliminate steady-state error
- `kd`: Derivative gain - responds to rate of change to reduce overshoot
- `output_limits`: Tuple of (min, max) output saturation limits

#### Tuning Tips

1. Start with kd=0, ki=0
2. Increase kp until the system oscillates
3. Reduce kp to half and increase kd to damp oscillations
4. Increase ki to eliminate steady-state error

### PD Controller

PD controller is PID without integral term. Useful when integral windup is a concern.

```python
from spacedyn.control import PDController

pd = PDController(kp=50.0, kd=10.0, output_limits=(-100, 100))
control = pd.control(error, error_dot, dt=0.01)
```

### LQR Controller

Linear Quadratic Regulator provides optimal control for linear systems by minimizing a quadratic cost function.

```python
from spacedyn.control import LQRController

# Linearized system matrices (discrete-time)
A = np.eye(4)
B = np.ones((4, 2))

# Cost matrices
Q = np.eye(4)  # State cost
R = 0.01 * np.eye(2)  # Control cost

# Create LQR controller
lqr = LQRController(A, B, Q, R)

# Compute control
control = lqr.control(state, target_state=target)
```

#### LQR Design Guidelines

- **Q matrix**: Increase to penalize state deviation
- **R matrix**: Increase to penalize control effort
- Trade-off: Larger Q = tighter tracking, more aggressive control
- Larger R = smoother control, slower response

### Feedforward Controller

Uses system model to anticipate and compensate for known dynamics.

```python
from spacedyn.control import FeedforwardController

# Define forward model
def forward_model(state):
    return predicted_dynamics

ff = FeedforwardController(forward_model, use_inverse_dynamics=False)
control = ff.control(state, desired_acceleration)
```

### Cascade Controller

Nested control loops with outer (slow) and inner (fast) controllers.

```python
from spacedyn.control import CascadeController, PDController

# Outer loop: position control
outer = PDController(kp=10.0, kd=0.0)

# Inner loop: velocity control
inner = PDController(kp=5.0, kd=1.0)

# Create cascade
cascade = CascadeController(outer, inner)

# Compute control
control = cascade.control(position_error, velocity_error, dt=0.01)
```

---

## Advanced Controllers

### Adaptive Controller

Model Reference Adaptive Control (MRAC) adjusts controller parameters online to handle model uncertainties.

```python
from spacedyn.control import AdaptiveController

# Reference model (desired closed-loop behavior)
Am = np.array([[-1, 0], [0, -1]])
Bm = np.eye(2)
Cm = np.eye(2)

# Create adaptive controller
adaptive = AdaptiveController(
    reference_model=(Am, Bm, Cm),
    adaptation_rate=1.0
)

# Compute control (adapts online)
control = adaptive.control(reference, state, dt=0.01)
```

#### When to Use

- Model parameters are uncertain or time-varying
- System dynamics change during operation
- Robustness to parameter variations is needed

#### Design Tips

- Higher adaptation rate = faster adaptation but more sensitivity to noise
- Reference model should specify desired performance
- Bounded adaptation can prevent parameter drift

### Robust Controller

#### Sliding Mode Control (SMC)

Provides robustness to model uncertainties and disturbances.

```python
from spacedyn.control import RobustController

# Sliding surface matrix
C = np.array([[1, 0], [0, 1]])

# Create robust controller
robust = RobustController(
    gain_matrix=C,
    reaching_law_gain=2.0,
    boundary_layer_width=0.01
)

# Compute control
error = target - current
control = robust.control(error, error_dot, dt=0.01)
```

#### H-Infinity Control

Guarantees performance bounds for uncertain systems.

```python
from spacedyn.control import HInfinityController

# System matrices
A = np.array([[-1, 0], [0, -1]])
B = np.ones((2, 1))
C = np.eye(2)
D = np.zeros((2, 1))

# Create H-infinity controller
hinf = HInfinityController(
    system_matrices=(A, B, C, D),
    performance_weight=1.0,
    gamma_target=1.0
)

control = hinf.control(state)
```

#### When to Use Robust Control

- Model uncertainties are significant
- Disturbances are large and unpredictable
- Guaranteed performance is required

### Model Predictive Controller (MPC)

Optimizes control sequence over a finite prediction horizon.

```python
from spacedyn.control import MPCController

# Discrete-time system
A = np.array([[0.9, 0], [0, 0.9]])
B = np.ones((2, 1))

# Create MPC
mpc = MPCController(
    A=A, B=B,
    prediction_horizon=20,
    control_horizon=10,
    state_cost=np.eye(2),
    control_cost=np.eye(1),
    control_constraints=(-1.0, 1.0)
)

# Compute control (solves optimization)
control = mpc.control(state, reference=target)
```

#### MPC Advantages

- Handles constraints explicitly
- Optimizes over future behavior
- Can handle multi-variable systems

#### Design Tips

- Longer prediction horizon = better performance, more computation
- Control horizon ≤ prediction horizon
- Use warm-starting for faster optimization

### Gain-Scheduled Controller

Adjusts controller gains based on scheduling variable (e.g., velocity, operating point).

```python
from spacedyn.control import GainScheduledController

# Operating points and corresponding gains
points = [0.0, 1.0, 2.0]
gains = [
    np.array([[1.0]]),
    np.array([[2.0]]),
    np.array([[3.0]])
]

# Create gain-scheduled controller
gsc = GainScheduledController(points, gains)

# Compute control (interpolates gain)
control = gsc.control(state, scheduling_var=1.5)
```

---

## Control Design Workflow

### 1. System Modeling

```python
from spacedyn import ModelParameters

# Create your system model
lp = create_simple_spacecraft_model()
```

### 2. System Analysis

```python
# Analyze system properties
# (Add specific analysis tools here)
```

### 3. Controller Design

```python
from spacedyn.control import PIDController

# Design controller
controller = PIDController(kp=1.0, ki=0.1, kd=0.5)
```

### 4. Simulation and Testing

```python
# Run simulation
for step in range(steps):
    # Measure
    output = system.output

    # Compute control
    error = reference - output
    control = controller.control(error, dt=dt)

    # Apply control
    system.input = control

    # Simulate
    system.step(dt)
```

### 5. Tuning and Validation

- Adjust gains based on performance
- Validate with different conditions
- Test robustness to disturbances

---

## Practical Examples

### Spacecraft Attitude Control

```python
from spacedyn.control import PIDController

# PID for attitude control
attitude_pid = PIDController(
    kp=2.0, ki=0.01, kd=0.5,
    output_limits=(-1.0, 1.0)  # Torque limits
)

while t < T:
    # Get current attitude (quaternion)
    q_current = get_quaternion()
    q_target = get_target_quaternion()

    # Compute error
    q_error = quaternion_error(q_target, q_current)

    # Control
    torque = attitude_pid.control(q_error, dt=dt)

    # Apply torque
    apply_torque(torque)
```

### Trajectory Tracking

```python
from spacedyn.control import PDController, FeedforwardController

# Feedforward + feedback
ff = FeedforwardController(inverse_dynamics_model)
pd = PDController(kp=100.0, kd=20.0)

while t < T:
    # Get desired trajectory
    q_d, dq_d, ddq_d = get_trajectory(t)

    # Feedforward
    u_ff = ff.control(state, ddq_d)

    # Feedback
    error = q_d - q
    u_fb = pd.control(error, dq_d - dq, dt=dt)

    # Total control
    u = u_ff + u_fb
```

---

## Performance Comparison

| Controller | Complexity | Robustness | Computation | Best For |
|------------|-----------|-----------|------------|---------|
| PID | Low | Low | Very Low | General purpose |
| LQR | Medium | Medium | Low | Linear systems |
| Adaptive | High | High | Medium | Uncertain systems |
| Robust | Medium | High | Low | Disturbance rejection |
| MPC | High | High | High | Constrained control |
| Gain-Scheduled | Medium | Medium | Low | Varying conditions |

---

## Tips and Best Practices

1. **Start Simple**: Begin with PID before moving to advanced controllers
2. **Anti-Windup**: Always use output limits with integral action
3. **Derivative Filtering**: Filter derivative term to reduce noise sensitivity
4. **Gain Scheduling**: Use for systems with significant parameter variations
5. **Simulation First**: Always test in simulation before hardware deployment
6. **Robustness Testing**: Test controllers with disturbances and uncertainties

---

## Troubleshooting

### Oscillations
- Reduce proportional gain (kp)
- Increase derivative gain (kd)

### Steady-State Error
- Increase integral gain (ki)
- Check for system saturation

### Slow Response
- Increase proportional gain (kp)
- Reduce integral gain (ki)

### Chattering (in SMC)
- Increase boundary layer width
- Add low-pass filter to control

---

## References

- Åström, K. J., & Hägglund, T. (2006). Advanced PID Control.
- Slotine, J. J. E., & Li, W. (1991). Applied Nonlinear Control.
- Boyd, S., & Barratt, C. (1991). Linear Controller Design.

---

**Last Updated**: 2026年2月18日
