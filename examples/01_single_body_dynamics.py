"""
Example 01: Single body dynamics

Demonstrates basic dynamics simulation of a single free-floating body.
"""

import numpy as np
import matplotlib.pyplot as plt
from spacedyn import ModelParameters, SpaceDynState, Kinematics, Dynamics
from spacedyn.models import create_simple_2link_model


def main():
    """Run single body dynamics simulation."""
    print("=== Single Body Dynamics Simulation ===\n")

    # Create a simple model
    lp = create_simple_2link_model()
    print(f"Created model with {lp.num_links} links")

    # Initialize state
    sv = SpaceDynState()
    sv.initialize(lp.num_links, lp.num_joints)

    # Set initial conditions
    # Base at origin, initially at rest
    sv.base_position = np.array([0.0, 0.0, 0.0])
    sv.base_velocity = np.array([0.1, 0.0, 0.0])  # Small initial velocity

    # Initial joint angles
    sv.joint_angles = np.array([0.5, -0.3])  # [shoulder, elbow] in radians
    sv.joint_velocities = np.array([0.0, 0.0])

    print(f"Initial state:")
    print(f"  Base position: {sv.base_position}")
    print(f"  Joint angles: {sv.joint_angles}")

    # Simulation parameters
    dt = 0.01  # Time step [s]
    T = 2.0    # Total time [s]
    steps = int(T / dt)

    # Storage for plotting
    time_history = []
    joint_angle_history = [[] for _ in range(lp.num_joints)]
    base_pos_history = []

    # Simulation loop
    print(f"\nRunning simulation for {T} seconds...")
    gravity = np.array([0.0, 0.0, 0.0])  # Zero gravity (space)

    for step in range(steps):
        t = step * dt
        time_history.append(t)

        # Store history
        base_pos_history.append(sv.base_position.copy())
        for i in range(lp.num_joints):
            joint_angle_history[i].append(sv.joint_angles[i])

        # Compute dynamics and integrate
        sv = Dynamics.f_dyn_rk(lp, sv, dt, gravity)

        # Print progress
        if (step + 1) % (steps // 10) == 0:
            print(f"  Progress: {(step+1)/steps*100:.1f}%")

    print("\nSimulation complete!")

    # Plot results
    plot_results(time_history, joint_angle_history, base_pos_history, lp.num_joints)


def plot_results(time_history, joint_angle_history, base_pos_history, num_joints):
    """Plot simulation results."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Single Body Dynamics Simulation", fontsize=14)

    # Joint angles
    ax = axes[0, 0]
    for i in range(num_joints):
        ax.plot(time_history, joint_angle_history[i], label=f"Joint {i+1}")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Joint Angle [rad]")
    ax.set_title("Joint Angles")
    ax.legend()
    ax.grid(True)

    # Base position
    ax = axes[0, 1]
    base_pos_array = np.array(base_pos_history)
    ax.plot(time_history, base_pos_array[:, 0], label="X")
    ax.plot(time_history, base_pos_array[:, 1], label="Y")
    ax.plot(time_history, base_pos_array[:, 2], label="Z")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Position [m]")
    ax.set_title("Base Position")
    ax.legend()
    ax.grid(True)

    # Base trajectory (3D)
    ax = axes[1, 0]
    ax = fig.add_subplot(2, 2, 3, projection='3d')
    ax.plot(base_pos_array[:, 0], base_pos_array[:, 1], base_pos_array[:, 2])
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.set_title("Base Trajectory (3D)")

    # Phase plot (joint angles vs velocities)
    ax = axes[1, 1]
    for i in range(num_joints):
        angles = np.array(joint_angle_history[i])
        velocities = np.gradient(angles, time_history)
        ax.plot(angles, velocities, label=f"Joint {i+1}")
    ax.set_xlabel("Angle [rad]")
    ax.set_ylabel("Velocity [rad/s]")
    ax.set_title("Phase Plot")
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.savefig("/home/toby/Code/PySpaceDyn/examples/example_01_single_body.png")
    print(f"\nPlot saved to: examples/example_01_single_body.png")
    # plt.show()


if __name__ == "__main__":
    main()
