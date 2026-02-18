"""
Example 15: Trajectory Tracking

Demonstrates trajectory tracking using feedforward + feedback control.
"""

import numpy as np
import matplotlib.pyplot as plt
from spacedyn import ModelParameters, SpaceDynState, Dynamics
from spacedyn.control import PDController, FeedforwardController, CascadeController
from spacedyn.models import create_simple_2link_model


def generate_polynomial_trajectory(
    t: np.ndarray,
    start_pos: float,
    end_pos: float,
    duration: float
) -> tuple:
    """Generate a fifth-order polynomial trajectory.

    Args:
        t: Time array
        start_pos: Starting position
        end_pos: Ending position
        duration: Duration of trajectory

    Returns:
        Tuple of (position, velocity, acceleration)
    """
    # Normalize time
    tau = np.clip(t / duration, 0, 1)

    # Fifth-order polynomial coefficients
    # q(tau) = a0 + a1*tau + a2*tau^2 + a3*tau^3 + a4*tau^4 + a5*tau^5
    # Boundary conditions:
    # q(0) = start_pos, q(1) = end_pos
    # q'(0) = q'(1) = 0
    # q''(0) = q''(1) = 0

    # Coefficients
    a0 = start_pos
    a1 = 0
    a2 = 0
    a3 = 10 * (end_pos - start_pos)
    a4 = -15 * (end_pos - start_pos)
    a5 = 6 * (end_pos - start_pos)

    # Position, velocity, acceleration
    q = a0 + a1*tau + a2*tau**2 + a3*tau**3 + a4*tau**4 + a5*tau**5
    dq = (a1 + 2*a2*tau + 3*a3*tau**2 + 4*a4*tau**3 + 5*a5*tau**4) / duration
    ddq = (2*a2 + 6*a3*tau + 12*a4*tau**2 + 20*a5*tau**3) / duration**2

    return q, dq, ddq


def generate_sinusoidal_trajectory(
    t: np.ndarray,
    amplitude: float,
    frequency: float,
    phase: float = 0.0
) -> tuple:
    """Generate a sinusoidal trajectory.

    Args:
        t: Time array
        amplitude: Amplitude of oscillation
        frequency: Frequency (rad/s)
        phase: Phase offset (rad)

    Returns:
        Tuple of (position, velocity, acceleration)
    """
    q = amplitude * np.sin(frequency * t + phase)
    dq = amplitude * frequency * np.cos(frequency * t + phase)
    ddq = -amplitude * frequency**2 * np.sin(frequency * t + phase)

    return q, dq, ddq


def generate_circular_trajectory(
    t: np.ndarray,
    radius: float,
    frequency: float,
    center: tuple = (0.0, 0.0)
) -> tuple:
    """Generate a 2D circular trajectory.

    Args:
        t: Time array
        radius: Circle radius
        frequency: Angular frequency (rad/s)
        center: Center position (x, y)

    Returns:
        Tuple of (position, velocity) as 2D arrays
    """
    cx, cy = center
    x = cx + radius * np.cos(frequency * t)
    y = cy + radius * np.sin(frequency * t)
    vx = -radius * frequency * np.sin(frequency * t)
    vy = radius * frequency * np.cos(frequency * t)

    pos = np.column_stack([x, y])
    vel = np.column_stack([vx, vy])

    return pos, vel


def feedforward_feedback_control():
    """Trajectory tracking with feedforward + feedback control."""
    print("=== Test 1: Feedforward + Feedback Control ===\n")

    # Create model
    model = create_simple_2link_model()
    print(f"Created 2-link model with {model.num_joints} joints")

    # Controller parameters
    kp = 100.0
    kd = 20.0
    pd_controller = PDController(kp, kd)
    print(f"PD controller: Kp={kp}, Kd={kd}")

    # Simulation parameters
    dt = 0.001
    T = 5.0
    steps = int(T / dt)
    time = np.arange(0, T, dt)

    # Generate trajectory
    traj_type = 'polynomial'
    if traj_type == 'polynomial':
        start_pos = np.array([0.0, 0.0])
        end_pos = np.array([np.pi/3, np.pi/4])
        duration = T

        traj_pos = []
        traj_vel = []
        traj_acc = []

        for i in range(model.num_joints):
            q, dq, ddq = generate_polynomial_trajectory(
                time, start_pos[i], end_pos[i], duration
            )
            traj_pos.append(q)
            traj_vel.append(dq)
            traj_acc.append(ddq)

        traj_pos = np.array(traj_pos).T
        traj_vel = np.array(traj_vel).T
        traj_acc = np.array(traj_acc).T

    elif traj_type == 'sinusoidal':
        amplitude = np.array([np.pi/3, np.pi/4])
        frequency = np.array([1.0, 1.5])

        traj_pos = []
        traj_vel = []
        traj_acc = []

        for i in range(model.num_joints):
            q, dq, ddq = generate_sinusoidal_trajectory(
                time, amplitude[i], frequency[i]
            )
            traj_pos.append(q)
            traj_vel.append(dq)
            traj_acc.append(ddq)

        traj_pos = np.array(traj_pos).T
        traj_vel = np.array(traj_vel).T
        traj_acc = np.array(traj_acc).T

    # Initial state
    joint_angles = traj_pos[0].copy()
    joint_velocities = traj_vel[0].copy()

    # Storage
    actual_pos = []
    actual_vel = []
    tracking_error = []
    control_ff = []
    control_fb = []
    control_total = []

    print(f"\nRunning simulation for {T} seconds...")
    print(f"Trajectory type: {traj_type}")

    for step in range(steps):
        # Get desired trajectory
        q_d = traj_pos[step]
        dq_d = traj_vel[step]
        ddq_d = traj_acc[step]

        # Tracking error
        error = q_d - joint_angles

        # Feedback control (PD)
        control_fb_t = np.array([
            pd_controller.control(np.array([error[i]]), np.array([dq_d[i] - joint_velocities[i]]), dt)[0]
            for i in range(model.num_joints)
        ])

        # Feedforward control (inverse dynamics approximation)
        # For simple dynamics: tau_ff = J * ddq_d
        inertias = np.array([0.5, 0.3])
        control_ff_t = inertias * ddq_d

        # Total control
        control_t = control_ff_t + control_fb_t

        # Dynamics
        joint_accelerations = control_t / inertias

        # Integrate
        joint_velocities += joint_accelerations * dt
        joint_angles += joint_velocities * dt

        # Store data
        actual_pos.append(joint_angles.copy())
        actual_vel.append(joint_velocities.copy())
        tracking_error.append(error.copy())
        control_ff.append(control_ff_t.copy())
        control_fb.append(control_fb_t.copy())
        control_total.append(control_t.copy())

        # Progress
        if (step + 1) % (steps // 10) == 0:
            print(f"  Progress: {(step+1)/steps*100:.1f}%")

    print("\nSimulation complete!")

    # Performance metrics
    actual_pos = np.array(actual_pos)
    tracking_error = np.array(tracking_error)
    rms_error = np.sqrt(np.mean(tracking_error**2))
    max_error = np.max(np.abs(tracking_error))

    print(f"\nPerformance:")
    print(f"  RMS tracking error: {np.degrees(rms_error):.3f} deg")
    print(f"  Max tracking error: {np.degrees(max_error):.3f} deg")

    return time, traj_pos, actual_pos, tracking_error, control_total


def cascade_control():
    """Cascade control (outer position loop, inner velocity loop)."""
    print("\n=== Test 2: Cascade Control ===\n")

    # Create model
    model = create_simple_2link_model()
    print(f"Created 2-link model with {model.num_joints} joints")

    # Cascade controller: outer position, inner velocity
    kp_outer = 50.0
    kd_outer = 0.0
    kp_inner = 20.0
    kd_inner = 5.0

    outer_controller = PDController(kp_outer, kd_outer)
    inner_controller = PDController(kp_inner, kd_inner)

    cascade = CascadeController(outer_controller, inner_controller)
    print(f"Cascade controller:")
    print(f"  Outer (position): Kp={kp_outer}, Kd={kd_outer}")
    print(f"  Inner (velocity): Kp={kp_inner}, Kd={kd_inner}")

    # Simulation parameters
    dt = 0.001
    T = 5.0
    steps = int(T / dt)
    time = np.arange(0, T, dt)

    # Generate trajectory
    traj_pos = []
    traj_vel = []

    for i in range(model.num_joints):
        q, dq, _ = generate_polynomial_trajectory(
            time, 0.0, np.pi/3, T
        )
        traj_pos.append(q)
        traj_vel.append(dq)

    traj_pos = np.array(traj_pos).T
    traj_vel = np.array(traj_vel).T

    # Initial state
    joint_angles = traj_pos[0].copy()
    joint_velocities = traj_vel[0].copy()

    # Storage
    actual_pos = []
    actual_vel = []
    tracking_error = []

    print(f"\nRunning simulation for {T} seconds...")

    for step in range(steps):
        # Desired trajectory
        q_d = traj_pos[step]
        dq_d = traj_vel[step]

        # Cascade control
        # Outer loop: position error -> velocity reference
        pos_error = q_d - joint_angles
        vel_reference = outer_controller.control(pos_error, dt=dt)

        # Inner loop: velocity error -> control
        vel_error = vel_reference - joint_velocities
        control = inner_controller.control(vel_error, dt=dt)

        # Dynamics
        inertias = np.array([0.5, 0.3])
        joint_accelerations = control / inertias

        # Integrate
        joint_velocities += joint_accelerations * dt
        joint_angles += joint_velocities * dt

        # Store data
        actual_pos.append(joint_angles.copy())
        actual_vel.append(joint_velocities.copy())
        tracking_error.append(pos_error.copy())

        # Progress
        if (step + 1) % (steps // 10) == 0:
            print(f"  Progress: {(step+1)/steps*100:.1f}%")

    print("\nSimulation complete!")

    # Performance metrics
    actual_pos = np.array(actual_pos)
    tracking_error = np.array(tracking_error)
    rms_error = np.sqrt(np.mean(tracking_error**2))
    max_error = np.max(np.abs(tracking_error))

    print(f"\nPerformance:")
    print(f"  RMS tracking error: {np.degrees(rms_error):.3f} deg")
    print(f"  Max tracking error: {np.degrees(max_error):.3f} deg")

    return time, traj_pos, actual_pos, tracking_error


def end_effector_tracking():
    """End-effector trajectory tracking."""
    print("\n=== Test 3: End-Effector Tracking ===\n")

    # Create 2-link planar robot
    link1_length = 1.0
    link2_length = 0.8

    # Simulation parameters
    dt = 0.001
    T = 10.0
    steps = int(T / dt)
    time = np.arange(0, T, dt)

    # Generate circular trajectory
    pos_traj, vel_traj = generate_circular_trajectory(
        time, radius=0.8, frequency=0.5, center=(1.0, 0.0)
    )

    # Controller
    kp = 20.0
    kd = 5.0
    pd_controller = PDController(kp, kd)
    print(f"PD controller: Kp={kp}, Kd={kd}")

    # Initial joint angles (for center position)
    # Simple inverse kinematics: use middle of workspace
    joint_angles = np.array([np.pi/4, np.pi/4])
    joint_velocities = np.zeros(2)

    # Storage
    ee_pos = []
    ee_error = []
    joint_pos = []

    print(f"\nRunning simulation for {T} seconds...")

    for step in range(steps):
        # Forward kinematics
        x1 = link1_length * np.cos(joint_angles[0])
        y1 = link1_length * np.sin(joint_angles[0])
        x2 = x1 + link2_length * np.cos(joint_angles[0] + joint_angles[1])
        y2 = y1 + link2_length * np.sin(joint_angles[0] + joint_angles[1])

        ee_current = np.array([x2, y2])
        ee_desired = pos_traj[step]

        # End-effector error
        ee_err = ee_desired - ee_current

        # Jacobian (for 2-link planar)
        J = np.array([
            [-link1_length * np.sin(joint_angles[0]) - link2_length * np.sin(joint_angles[0] + joint_angles[1]),
             -link2_length * np.sin(joint_angles[0] + joint_angles[1])],
            [link1_length * np.cos(joint_angles[0]) + link2_length * np.cos(joint_angles[0] + joint_angles[1]),
             link2_length * np.cos(joint_angles[0] + joint_angles[1])]
        ])

        # Control (resolved motion rate control)
        # dq = J^+ * (Kp * ee_error)
        J_pinv = np.linalg.pinv(J)
        dq_desired = J_pinv @ (kp * ee_err - kd * joint_velocities)

        # Update joint angles
        joint_velocities = dq_desired
        joint_angles += joint_velocities * dt

        # Store data
        ee_pos.append(ee_current)
        ee_error.append(ee_err)
        joint_pos.append(joint_angles.copy())

        # Progress
        if (step + 1) % (steps // 10) == 0:
            print(f"  Progress: {(step+1)/steps*100:.1f}%")

    print("\nSimulation complete!")

    # Performance metrics
    ee_pos = np.array(ee_pos)
    ee_error = np.array(ee_error)
    rms_error = np.sqrt(np.mean(ee_error**2))
    max_error = np.max(np.linalg.norm(ee_error, axis=1))

    print(f"\nPerformance:")
    print(f"  RMS tracking error: {rms_error:.4f} m")
    print(f"  Max tracking error: {max_error:.4f} m")

    return time, pos_traj, ee_pos, ee_error


def plot_results(
    time1, traj1, actual1, error1, ctrl1,
    time2, traj2, actual2, error2,
    time3, traj3, actual3, error3
):
    """Plot trajectory tracking results."""
    fig = plt.figure(figsize=(16, 12))

    # Test 1: Feedforward + Feedback
    ax = plt.subplot(3, 3, 1)
    ax.plot(time1, np.degrees(traj1[:, 0]), 'r--', linewidth=2, label='Desired J1')
    ax.plot(time1, np.degrees(actual1[:, 0]), 'b-', linewidth=2, label='Actual J1')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Angle [deg]')
    ax.set_title('FF+FB Control: Joint 1 Tracking')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = plt.subplot(3, 3, 2)
    ax.plot(time1, np.degrees(traj1[:, 1]), 'r--', linewidth=2, label='Desired J2')
    ax.plot(time1, np.degrees(actual1[:, 1]), 'b-', linewidth=2, label='Actual J2')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Angle [deg]')
    ax.set_title('FF+FB Control: Joint 2 Tracking')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = plt.subplot(3, 3, 3)
    ax.plot(time1, np.degrees(error1[:, 0]), 'b-', linewidth=2, label='J1 error')
    ax.plot(time1, np.degrees(error1[:, 1]), 'r-', linewidth=2, label='J2 error')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Error [deg]')
    ax.set_title('FF+FB Control: Tracking Errors')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Test 2: Cascade Control
    ax = plt.subplot(3, 3, 4)
    ax.plot(time2, np.degrees(traj2[:, 0]), 'r--', linewidth=2, label='Desired J1')
    ax.plot(time2, np.degrees(actual2[:, 0]), 'b-', linewidth=2, label='Actual J1')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Angle [deg]')
    ax.set_title('Cascade Control: Joint 1 Tracking')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = plt.subplot(3, 3, 5)
    ax.plot(time2, np.degrees(traj2[:, 1]), 'r--', linewidth=2, label='Desired J2')
    ax.plot(time2, np.degrees(actual2[:, 1]), 'b-', linewidth=2, label='Actual J2')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Angle [deg]')
    ax.set_title('Cascade Control: Joint 2 Tracking')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = plt.subplot(3, 3, 6)
    ax.plot(time2, np.degrees(error2[:, 0]), 'b-', linewidth=2, label='J1 error')
    ax.plot(time2, np.degrees(error2[:, 1]), 'r-', linewidth=2, label='J2 error')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Error [deg]')
    ax.set_title('Cascade Control: Tracking Errors')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Test 3: End-Effector Tracking
    ax = plt.subplot(3, 3, 7)
    ax.plot(traj3[:, 0], traj3[:, 1], 'r--', linewidth=2, label='Desired')
    ax.plot(actual3[:, 0], actual3[:, 1], 'b-', linewidth=2, label='Actual')
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_title('End-Effector Tracking: Trajectory')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axis('equal')

    ax = plt.subplot(3, 3, 8)
    ax.plot(time3, error3[:, 0], 'b-', linewidth=2, label='X error')
    ax.plot(time3, error3[:, 1], 'r-', linewidth=2, label='Y error')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Error [m]')
    ax.set_title('End-Effector Tracking: Cartesian Errors')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = plt.subplot(3, 3, 9)
    ax.plot(time3, np.linalg.norm(error3, axis=1), 'k-', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Error Norm [m]')
    ax.set_title('End-Effector Tracking: Total Error')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("/home/toby/Code/PySpaceDyn/examples/example_15_trajectory_tracking.png")
    print(f"\nPlot saved to: examples/example_15_trajectory_tracking.png")
    # plt.show()


def main():
    """Run all trajectory tracking tests."""
    print("=" * 60)
    print("Trajectory Tracking Demonstration")
    print("=" * 60)

    # Test 1: Feedforward + Feedback Control
    time1, traj1, actual1, error1, ctrl1 = feedforward_feedback_control()

    # Test 2: Cascade Control
    time2, traj2, actual2, error2 = cascade_control()

    # Test 3: End-Effector Tracking
    time3, traj3, actual3, error3 = end_effector_tracking()

    # Plot results
    plot_results(
        time1, traj1, actual1, error1, ctrl1,
        time2, traj2, actual2, error2,
        time3, traj3, actual3, error3
    )

    print("\n" + "=" * 60)
    print("All tests completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
