"""
Example 14: PID Control

Demonstrates PID controller for spacecraft attitude control and joint control.
"""

import numpy as np
import matplotlib.pyplot as plt
from spacedyn import ModelParameters, SpaceDynState, Dynamics
from spacedyn.control import PIDController, PDController
from spacedyn.models import create_simple_spacecraft_model, create_simple_2link_model


def pid_attitude_control():
    """PID controller for spacecraft attitude control."""
    print("=== Test 1: PID Attitude Control ===\n")

    # Create spacecraft model
    model = create_simple_spacecraft_model()
    print(f"Created spacecraft model")

    # PID controller parameters
    kp = 2.0  # Proportional gain
    ki = 0.1  # Integral gain
    kd = 0.5  # Derivative gain

    pid = PIDController(kp, ki, kd, output_limits=(-1.0, 1.0))
    print(f"PID controller: Kp={kp}, Ki={ki}, Kd={kd}")

    # Simulation parameters
    dt = 0.01
    T = 10.0
    steps = int(T / dt)

    # Initial state
    current_angle = 0.0
    current_angular_velocity = 0.0

    # Target angle (setpoint)
    target_angle = np.pi / 2  # 90 degrees
    print(f"Target angle: {np.degrees(target_angle):.1f} deg")

    # Storage
    time_data = []
    angle_data = []
    velocity_data = []
    error_data = []
    control_data = []

    print(f"\nRunning simulation for {T} seconds...")

    for step in range(steps):
        t = step * dt

        # Tracking error
        error = target_angle - current_angle

        # PID control
        control = pid.control(np.array([error]), dt=dt)[0]

        # Simple dynamics (single-axis)
        # J * alpha = torque
        inertia = 1.0
        angular_acceleration = control / inertia

        # Integrate
        current_angular_velocity += angular_acceleration * dt
        current_angle += current_angular_velocity * dt

        # Store data
        time_data.append(t)
        angle_data.append(current_angle)
        velocity_data.append(current_angular_velocity)
        error_data.append(error)
        control_data.append(control)

        # Progress
        if (step + 1) % (steps // 10) == 0:
            print(f"  Progress: {(step+1)/steps*100:.1f}%")

    print("\nSimulation complete!")

    # Performance metrics
    final_error = abs(target_angle - current_angle)
    settling_time_idx = np.argmax(np.abs(np.array(error_data)) < 0.01 * np.pi/180)
    settling_time = time_data[settling_time_idx] if settling_time_idx > 0 else T

    print(f"\nPerformance:")
    print(f"  Final error: {np.degrees(final_error):.3f} deg")
    print(f"  Settling time (1%): {settling_time:.2f} s")
    print(f"  Overshoot: {np.degrees(max(angle_data) - target_angle):.3f} deg")

    return time_data, angle_data, velocity_data, error_data, control_data


def pd_joint_control():
    """PD controller for joint angle control."""
    print("\n=== Test 2: PD Joint Control ===\n")

    # Create 2-link model
    model = create_simple_2link_model()
    print(f"Created 2-link model with {model.num_joints} joints")

    # PD controller parameters
    kp = 50.0  # Proportional gain
    kd = 10.0  # Derivative gain

    # Separate PD controllers for each joint
    pd_controllers = [PDController(kp, kd) for _ in range(model.num_joints)]
    print(f"PD controller: Kp={kp}, Kd={kd}")

    # Simulation parameters
    dt = 0.001
    T = 5.0
    steps = int(T / dt)

    # Initial state
    joint_angles = np.array([0.0, 0.0])
    joint_velocities = np.array([0.0, 0.0])

    # Target angles
    target_angles = np.array([np.pi/4, np.pi/3])
    print(f"Target angles: {np.degrees(target_angles)} deg")

    # Storage
    time_data = []
    angles_data = []
    velocities_data = []
    errors_data = []
    control_data = []

    print(f"\nRunning simulation for {T} seconds...")

    for step in range(steps):
        t = step * dt

        # Tracking errors
        errors = target_angles - joint_angles

        # PD control for each joint
        controls = np.array([
            pd_controllers[i].control(np.array([errors[i]]), np.array([-joint_velocities[i]]), dt)[0]
            for i in range(model.num_joints)
        ])

        # Simple joint dynamics (decoupled)
        # J * qdd = tau
        inertias = np.array([0.5, 0.3])
        joint_accelerations = controls / inertias

        # Integrate
        joint_velocities += joint_accelerations * dt
        joint_angles += joint_velocities * dt

        # Store data
        time_data.append(t)
        angles_data.append(joint_angles.copy())
        velocities_data.append(joint_velocities.copy())
        errors_data.append(errors.copy())
        control_data.append(controls.copy())

        # Progress
        if (step + 1) % (steps // 10) == 0:
            print(f"  Progress: {(step+1)/steps*100:.1f}%")

    print("\nSimulation complete!")

    # Performance metrics
    angles_data = np.array(angles_data)
    errors_data = np.array(errors_data)

    print(f"\nPerformance:")
    for i in range(model.num_joints):
        final_error = abs(errors_data[-1, i])
        print(f"  Joint {i+1} final error: {np.degrees(final_error):.3f} deg")

    return time_data, angles_data, velocities_data, errors_data, control_data


def pid_disturbance_rejection():
    """PID controller with disturbance rejection."""
    print("\n=== Test 3: PID Disturbance Rejection ===\n")

    # Create spacecraft model
    model = create_simple_spacecraft_model()
    print(f"Created spacecraft model")

    # PID controller
    kp = 5.0
    ki = 2.0
    kd = 1.0

    pid = PIDController(kp, ki, kd, output_limits=(-2.0, 2.0))
    print(f"PID controller: Kp={kp}, Ki={ki}, Kd={kd}")

    # Simulation parameters
    dt = 0.01
    T = 20.0
    steps = int(T / dt)

    # State
    current_angle = 0.0
    current_angular_velocity = 0.0
    target_angle = 0.0

    # Disturbance
    disturbance_start = int(5.0 / dt)
    disturbance_end = int(10.0 / dt)
    disturbance_magnitude = 0.5

    # Storage
    time_data = []
    angle_data = []
    velocity_data = []
    control_data = []
    disturbance_data = []

    print(f"\nRunning simulation with disturbance from 5s to 10s...")

    for step in range(steps):
        t = step * dt

        # Add disturbance
        if disturbance_start <= step < disturbance_end:
            disturbance = disturbance_magnitude * np.sin(2 * np.pi * 0.5 * (t - 5.0))
        else:
            disturbance = 0.0

        # Tracking error
        error = target_angle - current_angle

        # PID control
        control = pid.control(np.array([error]), dt=dt)[0]

        # Dynamics with disturbance
        inertia = 1.0
        angular_acceleration = (control + disturbance) / inertia

        # Integrate
        current_angular_velocity += angular_acceleration * dt
        current_angle += current_angular_velocity * dt

        # Store data
        time_data.append(t)
        angle_data.append(current_angle)
        velocity_data.append(current_angular_velocity)
        control_data.append(control)
        disturbance_data.append(disturbance)

        # Progress
        if (step + 1) % (steps // 10) == 0:
            print(f"  Progress: {(step+1)/steps*100:.1f}%")

    print("\nSimulation complete!")

    # Performance metrics
    max_deviation = max(abs(np.array(angle_data)))
    recovery_error = abs(angle_data[disturbance_end]) if disturbance_end < len(angle_data) else 0.0

    print(f"\nPerformance:")
    print(f"  Maximum deviation: {np.degrees(max_deviation):.3f} deg")
    print(f"  Recovery error (at t=10s): {np.degrees(recovery_error):.3f} deg")

    return time_data, angle_data, velocity_data, control_data, disturbance_data


def plot_results(
    time1, angle1, vel1, err1, ctrl1,
    time2, angles2, vels2, errs2, ctrl2,
    time3, angle3, vel3, ctrl3, dist3
):
    """Plot PID control results."""
    fig = plt.figure(figsize=(16, 12))

    # Test 1: Attitude Control
    ax = plt.subplot(3, 3, 1)
    ax.plot(time1, np.degrees(angle1), 'b-', linewidth=2, label='Current')
    ax.axhline(np.degrees(np.pi/2), 'r--', linewidth=2, label='Target')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Angle [deg]')
    ax.set_title('PID Attitude Control: Angle')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = plt.subplot(3, 3, 2)
    ax.plot(time1, vel1, 'b-', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Angular Velocity [rad/s]')
    ax.set_title('PID Attitude Control: Angular Velocity')
    ax.grid(True, alpha=0.3)

    ax = plt.subplot(3, 3, 3)
    ax.plot(time1, ctrl1, 'g-', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Control Torque [Nm]')
    ax.set_title('PID Attitude Control: Control Input')
    ax.grid(True, alpha=0.3)

    # Test 2: Joint Control
    ax = plt.subplot(3, 3, 4)
    ax.plot(time2, np.degrees(np.array(angles2)[:, 0]), 'b-', linewidth=2, label='Joint 1')
    ax.plot(time2, np.degrees(np.array(angles2)[:, 1]), 'r-', linewidth=2, label='Joint 2')
    ax.axhline(np.degrees(np.pi/4), 'b--', linewidth=1, label='Target J1')
    ax.axhline(np.degrees(np.pi/3), 'r--', linewidth=1, label='Target J2')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Angle [deg]')
    ax.set_title('PD Joint Control: Joint Angles')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = plt.subplot(3, 3, 5)
    ax.plot(time2, np.array(vels2)[:, 0], 'b-', linewidth=2, label='Joint 1')
    ax.plot(time2, np.array(vels2)[:, 1], 'r-', linewidth=2, label='Joint 2')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Velocity [rad/s]')
    ax.set_title('PD Joint Control: Joint Velocities')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = plt.subplot(3, 3, 6)
    ax.plot(time2, np.array(ctrl2)[:, 0], 'b-', linewidth=2, label='Joint 1')
    ax.plot(time2, np.array(ctrl2)[:, 1], 'r-', linewidth=2, label='Joint 2')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Torque [Nm]')
    ax.set_title('PD Joint Control: Control Torques')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Test 3: Disturbance Rejection
    ax = plt.subplot(3, 3, 7)
    ax.plot(time3, np.degrees(angle3), 'b-', linewidth=2, label='Angle')
    ax.plot(time3, np.degrees(dist3) * 5, 'r--', linewidth=1, label='Disturbance (x5)')
    ax.axvspan(5.0, 10.0, alpha=0.2, color='red', label='Disturbance')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Angle [deg]')
    ax.set_title('PID Disturbance Rejection: Angle')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = plt.subplot(3, 3, 8)
    ax.plot(time3, vel3, 'b-', linewidth=2)
    ax.axvspan(5.0, 10.0, alpha=0.2, color='red')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Angular Velocity [rad/s]')
    ax.set_title('PID Disturbance Rejection: Angular Velocity')
    ax.grid(True, alpha=0.3)

    ax = plt.subplot(3, 3, 9)
    ax.plot(time3, ctrl3, 'g-', linewidth=2)
    ax.axvspan(5.0, 10.0, alpha=0.2, color='red')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Control Torque [Nm]')
    ax.set_title('PID Disturbance Rejection: Control Input')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("/home/toby/Code/PySpaceDyn/examples/example_14_pid_control.png")
    print(f"\nPlot saved to: examples/example_14_pid_control.png")
    # plt.show()


def main():
    """Run all PID control tests."""
    print("=" * 60)
    print("PID Control Demonstration")
    print("=" * 60)

    # Test 1: Attitude Control
    time1, angle1, vel1, err1, ctrl1 = pid_attitude_control()

    # Test 2: Joint Control
    time2, angles2, vels2, errs2, ctrl2 = pd_joint_control()

    # Test 3: Disturbance Rejection
    time3, angle3, vel3, ctrl3, dist3 = pid_disturbance_rejection()

    # Plot results
    plot_results(
        time1, angle1, vel1, err1, ctrl1,
        time2, angles2, vels2, errs2, ctrl2,
        time3, angle3, vel3, ctrl3, dist3
    )

    print("\n" + "=" * 60)
    print("All tests completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
