"""
Example 05: PID control

Demonstrates PID controller for joint position control.
"""

import numpy as np
import matplotlib.pyplot as plt
from spacedyn import ModelParameters, SpaceDynState, Dynamics, Kinematics
from spacedyn.models import create_simple_2link_model
from spacedyn.control import PIDController, PDController
from spacedyn.utils import plot_joint_angles


def main():
    """Run PID control demonstration."""
    print("=== PID Control Demonstration ===\n")

    # Create model
    lp = create_simple_2link_model()
    print(f"Created model with {lp.num_links} links")

    # Initialize state
    sv = SpaceDynState()
    sv.initialize(lp.num_links, lp.num_joints)
    sv.base_position = np.array([0.0, 0.0, 0.0])
    sv.base_velocity = np.array([0.0, 0.0, 0.0])

    # Initial joint angles
    initial_angles = np.array([0.0, 0.0])
    target_angles = np.array([np.pi/2, -np.pi/4])  # [90, -45] degrees

    sv.joint_angles = initial_angles
    sv.joint_velocities = np.array([0.0, 0.0])

    print(f"\nInitial angles: {initial_angles * 180/np.pi} deg")
    print(f"Target angles:  {target_angles * 180/np.pi} deg")

    # Create PID controllers for each joint
    # Joint 1: larger Kp, smaller Kd
    pid1 = PIDController(kp=50.0, ki=5.0, kd=10.0, output_limits=(-100, 100))

    # Joint 2: different tuning
    pid2 = PIDController(kp=30.0, ki=3.0, kd=5.0, output_limits=(-50, 50))

    controllers = [pid1, pid2]

    print("\n" + "="*50)
    print("PID Controller Gains")
    print("="*50)
    for i, pid in enumerate(controllers):
        print(f"\nJoint {i+1}:")
        print(f"  Kp = {pid.kp:.1f}")
        print(f"  Ki = {pid.ki:.1f}")
        print(f"  Kd = {pid.kd:.1f}")

    # Simulation parameters
    dt = 0.001
    T = 5.0
    steps = int(T / dt)

    # Storage for plotting
    time_history = []
    angle_history = [[] for _ in range(lp.num_joints)]
    target_history = [[] for _ in range(lp.num_joints)]
    torque_history = [[] for _ in range(lp.num_joints)]

    print(f"\nRunning PID control for {T} seconds...")
    gravity = np.array([0.0, 0.0, 0.0])

    for step in range(steps):
        t = step * dt
        time_history.append(t)

        # Compute error
        error = target_angles - sv.joint_angles
        error_dot = -sv.joint_velocities  # derivative of error

        # Compute control torques
        torques = np.zeros(lp.num_joints)
        for i, controller in enumerate(controllers):
            torques[i] = controller.control(error[i], error_dot=error_dot[i], dt=dt)

        # Apply torques
        sv.joint_torques = torques

        # Store history
        for i in range(lp.num_joints):
            angle_history[i].append(sv.joint_angles[i])
            target_history[i].append(target_angles[i])
            torque_history[i].append(torques[i])

        # Integrate
        sv = Dynamics.f_dyn_rk(lp, sv, dt, gravity)

        # Print progress
        if (step + 1) % (steps // 10) == 0:
            print(f"  Progress: {(step+1)/steps*100:.1f}%, "
                  f"Error: {np.linalg.norm(error)*180/np.pi:.2f} deg")

    print("\nSimulation complete!")

    # Convert to numpy arrays
    time_array = np.array(time_history)
    angle_array = np.array(angle_history).T  # Shape: (steps, num_joints)
    target_array = np.array(target_history).T  # Shape: (steps, num_joints)
    torque_array = np.array(torque_history).T  # Shape: (steps, num_joints)

    # Compute settling time
    print("\n" + "="*50)
    print("Control Performance")
    print("="*50)
    for i in range(lp.num_joints):
        # Find when error stays within 1%
        error = np.abs(angle_array[:, i] - target_array[:, i]) * 180/np.pi
        settled_idx = np.where(error < 1.0)[0]
        if len(settled_idx) > 0:
            settling_time = time_array[settled_idx[0]]
            print(f"\nJoint {i+1}:")
            print(f"  Final error: {error[-1]:.3f} deg")
            print(f"  Settling time: {settling_time:.3f} s")
            print(f"  Max overshoot: {np.max(error):.3f} deg")

    # Trajectory tracking demo
    print("\n" + "="*50)
    print("Demo: Trajectory Tracking")
    print("="*50)

    # Reset
    sv = SpaceDynState()
    sv.initialize(lp.num_links, lp.num_joints)
    sv.base_position = np.array([0.0, 0.0, 0.0])

    # Define sinusoidal trajectory
    T_track = 10.0
    steps_track = int(T_track / dt)
    time_track = np.linspace(0, T_track, steps_track)

    trajectory_angles = np.column_stack([
        np.pi/4 * (1 - np.cos(2*np.pi*0.1*time_track)),  # Joint 1
        np.pi/6 * np.sin(2*np.pi*0.2*time_track)          # Joint 2
    ])

    # Reset controllers
    for controller in controllers:
        controller.reset()

    # Storage
    track_angle_history = [[] for _ in range(lp.num_joints)]
    track_target_history = [[] for _ in range(lp.num_joints)]
    track_torque_history = [[] for _ in range(lp.num_joints)]

    print("\nTracking sinusoidal trajectory...")

    for step in range(steps_track):
        target = trajectory_angles[step, :]

        # Compute error
        error = target - sv.joint_angles
        error_dot = -sv.joint_velocities

        # Compute control
        torques = np.zeros(lp.num_joints)
        for i, controller in enumerate(controllers):
            torques[i] = controller.control(error[i], error_dot=error_dot[i], dt=dt)

        sv.joint_torques = torques

        # Store
        for i in range(lp.num_joints):
            track_angle_history[i].append(sv.joint_angles[i])
            track_target_history[i].append(target[i])
            track_torque_history[i].append(torques[i])

        # Integrate
        sv = Dynamics.f_dyn_rk(lp, sv, dt, gravity)

    # Compute tracking error
    track_angle_array = np.array(track_angle_history).T  # Shape: (steps, num_joints)
    track_target_array = np.array(track_target_history).T  # Shape: (steps, num_joints)
    tracking_error = track_angle_array - track_target_array

    print(f"\nTracking RMS error:")
    for i in range(lp.num_joints):
        rms_error = np.sqrt(np.mean(tracking_error[:, i]**2)) * 180/np.pi
        print(f"  Joint {i+1}: {rms_error:.3f} deg")

    # Plot results
    plot_results(time_array, angle_array, target_array, torque_array,
                time_track, track_angle_array, track_target_array)


def plot_results(time_array, angles, targets, torques,
                time_track, track_angles, track_targets):
    """Plot control results."""
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle("PID Control Demonstration", fontsize=14)

    # Step response - Joint 1
    ax = axes[0, 0]
    ax.plot(time_array, angles[:, 0] * 180/np.pi, label='Actual', linewidth=2)
    ax.plot(time_array, targets[:, 0] * 180/np.pi, '--', label='Target', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Angle [deg]')
    ax.set_title('Step Response: Joint 1')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Step response - Joint 2
    ax = axes[0, 1]
    ax.plot(time_array, angles[:, 1] * 180/np.pi, label='Actual', linewidth=2)
    ax.plot(time_array, targets[:, 1] * 180/np.pi, '--', label='Target', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Angle [deg]')
    ax.set_title('Step Response: Joint 2')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Control torques
    ax = axes[1, 0]
    ax.plot(time_array, torques[:, 0], label='Joint 1', linewidth=2)
    ax.plot(time_array, torques[:, 1], label='Joint 2', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Torque [Nm]')
    ax.set_title('Control Torques (Step Response)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Tracking error
    ax = axes[1, 1]
    track_error = track_angles - track_targets
    ax.plot(time_track, track_error[:, 0] * 180/np.pi, label='Joint 1', linewidth=2)
    ax.plot(time_track, track_error[:, 1] * 180/np.pi, label='Joint 2', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Tracking Error [deg]')
    ax.set_title('Trajectory Tracking Error')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Trajectory tracking - Joint 1
    ax = axes[2, 0]
    ax.plot(time_track, track_angles[:, 0] * 180/np.pi, label='Actual', linewidth=2)
    ax.plot(time_track, track_targets[:, 0] * 180/np.pi, '--', label='Target', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Angle [deg]')
    ax.set_title('Trajectory Tracking: Joint 1')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Trajectory tracking - Joint 2
    ax = axes[2, 1]
    ax.plot(time_track, track_angles[:, 1] * 180/np.pi, label='Actual', linewidth=2)
    ax.plot(time_track, track_targets[:, 1] * 180/np.pi, '--', label='Target', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Angle [deg]')
    ax.set_title('Trajectory Tracking: Joint 2')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("/home/toby/Code/PySpaceDyn/examples/example_05_pid_control.png")
    print(f"\nPlot saved to: examples/example_05_pid_control.png")
    # plt.show()


if __name__ == "__main__":
    main()
