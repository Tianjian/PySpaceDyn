"""
Example 03: Forward dynamics

Demonstrates forward dynamics simulation with joint torques.
"""

import numpy as np
import matplotlib.pyplot as plt
from spacedyn import ModelParameters, SpaceDynState, Kinematics, Dynamics, CoordinateTransforms
from spacedyn.models import create_simple_2link_model
from spacedyn.utils import plot_joint_angles, plot_energy


def main():
    """Run forward dynamics simulation."""
    print("=== Forward Dynamics Simulation ===\n")

    # Create model
    lp = create_simple_2link_model()
    print(f"Created model with {lp.num_links} links")

    # Initialize state
    sv = SpaceDynState()
    sv.initialize(lp.num_links, lp.num_joints)

    # Initial conditions
    sv.base_position = np.array([0.0, 0.0, 0.0])
    sv.base_velocity = np.array([0.0, 0.0, 0.0])
    sv.joint_angles = np.array([0.0, 0.0])  # Arms hanging down
    sv.joint_velocities = np.array([0.0, 0.0])

    print(f"\nInitial state:")
    print(f"  Base position: {sv.base_position}")
    print(f"  Joint angles: {sv.joint_angles}")

    # Simulation parameters
    dt = 0.001  # Time step [s]
    T = 5.0     # Total time [s]
    steps = int(T / dt)

    # Storage for plotting
    time_history = []
    joint_angle_history = [[] for _ in range(lp.num_joints)]
    joint_velocity_history = [[] for _ in range(lp.num_joints)]
    joint_acceleration_history = [[] for _ in range(lp.num_joints)]
    joint_torque_history = [[] for _ in range(lp.num_joints)]

    # Energy storage
    kinetic_energy_history = []
    potential_energy_history = []

    # Initialize energy computation variables
    base_kinetic_energy_history = []
    link_kinetic_energy_history = [[] for _ in range(lp.num_links)]

    print(f"\nRunning simulation for {T} seconds with {steps} steps...")
    gravity = np.array([0.0, 0.0, 0.0])  # Zero gravity (space)

    for step in range(steps):
        t = step * dt

        # Apply sinusoidal joint torques
        # Joint 1: sinusoidal torque
        tau1 = 2.0 * np.sin(2 * np.pi * 0.5 * t)
        # Joint 2: sinusoidal torque with different frequency
        tau2 = 1.0 * np.sin(2 * np.pi * 0.3 * t + np.pi/4)

        sv.joint_torques = np.array([tau1, tau2])

        # Store history
        time_history.append(t)
        for i in range(lp.num_joints):
            joint_angle_history[i].append(sv.joint_angles[i])
            joint_velocity_history[i].append(sv.joint_velocities[i])
            joint_acceleration_history[i].append(sv.joint_accelerations[i])
            joint_torque_history[i].append(sv.joint_torques[i])

        # Compute energy (simplified for space robot - zero PE in zero gravity)
        KE_total = 0.0
        # Base kinetic energy
        v0_sq = np.sum(sv.base_velocity**2)
        w0_sq = np.sum(sv.base_angular_velocity**2)
        KE_total += 0.5 * lp.base_params.mass * v0_sq
        KE_total += 0.5 * np.dot(sv.base_angular_velocity,
                                  lp.base_params.inertia @ sv.base_angular_velocity)
        # Link kinetic energy
        for i in range(lp.num_links):
            if len(sv.link_velocities) > i:
                vi_sq = np.sum(sv.link_velocities[i]**2)
                wi_sq = np.sum(sv.link_angular_velocities[i]**2)
                KE_total += 0.5 * lp.link_params[i].mass * vi_sq
                KE_total += 0.5 * np.dot(sv.link_angular_velocities[i],
                                         lp.link_params[i].inertia @ sv.link_angular_velocities[i])

        kinetic_energy_history.append(KE_total)
        potential_energy_history.append(0.0)  # Zero gravity = zero potential energy

        # Integrate one step
        sv = Dynamics.f_dyn_rk(lp, sv, dt, gravity)

        # Print progress
        if (step + 1) % (steps // 10) == 0:
            print(f"  Progress: {(step+1)/steps*100:.1f}%")

    print("\nSimulation complete!")

    # Convert to numpy arrays
    time_array = np.array(time_history)
    joint_angle_array = np.array(joint_angle_history).T  # Shape: (steps, num_joints)
    joint_velocity_array = np.array(joint_velocity_history).T  # Shape: (steps, num_joints)
    joint_torque_array = np.array(joint_torque_history).T  # Shape: (steps, num_joints)

    # Print statistics
    print("\n" + "="*50)
    print("Statistics")
    print("="*50)
    for i in range(lp.num_joints):
        print(f"\nJoint {i+1}:")
        print(f"  Angle range:     [{np.min(joint_angle_array[:, i])*180/np.pi:.1f}, "
              f"{np.max(joint_angle_array[:, i])*180/np.pi:.1f}] deg")
        print(f"  Max velocity:    {np.max(np.abs(joint_velocity_array[:, i])):.2f} rad/s")
        print(f"  Max torque:      {np.max(np.abs(joint_torque_array[:, i])):.2f} Nm")

    # Plot results
    plot_results(time_array, joint_angle_array, joint_velocity_array,
                joint_torque_array, kinetic_energy_history, potential_energy_history)


def plot_results(time_array, joint_angles, joint_velocities, joint_torques,
                kinetic_energy, potential_energy):
    """Plot simulation results."""
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle("Forward Dynamics Simulation", fontsize=14)

    # Joint angles
    ax = axes[0, 0]
    for i in range(joint_angles.shape[1]):
        ax.plot(time_array, joint_angles[:, i] * 180/np.pi, label=f'Joint {i+1}', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Angle [deg]')
    ax.set_title('Joint Angles')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Joint velocities
    ax = axes[0, 1]
    for i in range(joint_velocities.shape[1]):
        ax.plot(time_array, joint_velocities[:, i], label=f'Joint {i+1}', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Velocity [rad/s]')
    ax.set_title('Joint Velocities')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Joint torques
    ax = axes[1, 0]
    for i in range(joint_torques.shape[1]):
        ax.plot(time_array, joint_torques[:, i], label=f'Joint {i+1}', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Torque [Nm]')
    ax.set_title('Applied Joint Torques')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Energy
    ax = axes[1, 1]
    total_energy = np.array(kinetic_energy) + np.array(potential_energy)
    ax.plot(time_array, kinetic_energy, label='Kinetic', linewidth=2)
    ax.plot(time_array, potential_energy, label='Potential', linewidth=2)
    ax.plot(time_array, total_energy, '--', label='Total', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Energy [J]')
    ax.set_title('System Energy')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Phase portrait - Joint 1
    ax = axes[2, 0]
    ax.plot(joint_angles[:, 0] * 180/np.pi, joint_velocities[:, 0], linewidth=1, alpha=0.7)
    ax.scatter(joint_angles[0, 0] * 180/np.pi, joint_velocities[0, 0],
               marker='*', s=100, c='green', label='Start')
    ax.scatter(joint_angles[-1, 0] * 180/np.pi, joint_velocities[-1, 0],
               marker='*', s=100, c='red', label='End')
    ax.set_xlabel('Joint 1 Angle [deg]')
    ax.set_ylabel('Joint 1 Velocity [rad/s]')
    ax.set_title('Phase Portrait - Joint 1')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Phase portrait - Joint 2
    ax = axes[2, 1]
    ax.plot(joint_angles[:, 1] * 180/np.pi, joint_velocities[:, 1], linewidth=1, alpha=0.7)
    ax.scatter(joint_angles[0, 1] * 180/np.pi, joint_velocities[0, 1],
               marker='*', s=100, c='green', label='Start')
    ax.scatter(joint_angles[-1, 1] * 180/np.pi, joint_velocities[-1, 1],
               marker='*', s=100, c='red', label='End')
    ax.set_xlabel('Joint 2 Angle [deg]')
    ax.set_ylabel('Joint 2 Velocity [rad/s]')
    ax.set_title('Phase Portrait - Joint 2')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("/home/toby/Code/PySpaceDyn/examples/example_03_forward_dynamics.png")
    print(f"\nPlot saved to: examples/example_03_forward_dynamics.png")
    # plt.show()


if __name__ == "__main__":
    main()
