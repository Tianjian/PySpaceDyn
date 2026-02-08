"""
Example 04: Inverse dynamics

Demonstrates inverse dynamics (RNE) for computing required torques.
"""

import numpy as np
import matplotlib.pyplot as plt
from spacedyn import ModelParameters, SpaceDynState, Kinematics, Dynamics, CoordinateTransforms
from spacedyn.models import create_simple_2link_model


def main():
    """Run inverse dynamics demonstration."""
    print("=== Inverse Dynamics Demonstration ===\n")

    # Create model
    lp = create_simple_2link_model()
    print(f"Created model with {lp.num_links} links")

    # Initialize state
    sv = SpaceDynState()
    sv.initialize(lp.num_links, lp.num_joints)

    # Time parameters
    dt = 0.01
    T = 10.0
    steps = int(T / dt)

    # Storage for comparison
    time_history = []
    fd_torque_history = [[] for _ in range(lp.num_joints)]
    id_torque_history = [[] for _ in range(lp.num_joints)]

    print("\n" + "="*50)
    print("Testing: Forward Dynamics vs Inverse Dynamics")
    print("="*50)

    # Simulation loop
    for step in range(steps):
        t = step * dt
        time_history.append(t)

        # Apply joint torques
        tau1 = 1.0 * np.sin(t)
        tau2 = 0.5 * np.cos(1.5 * t)
        sv.joint_torques = np.array([tau1, tau2])

        # 1. Forward Dynamics: compute accelerations from torques
        sv_fd = sv.copy()
        sv_fd.joint_torques = np.array([tau1, tau2])
        sv_fd = Dynamics.f_dyn(lp, sv_fd, gravity=np.array([0.0, 0.0, 0.0]))

        # Store forward dynamics results
        for i in range(lp.num_joints):
            fd_torque_history[i].append(sv_fd.joint_torques[i])

        # 2. Inverse Dynamics: compute required torques for same accelerations
        sv_id = sv_fd.copy()
        # Ensure accelerations are set
        sv_id.vd0 = sv_fd.vd0.copy()
        sv_id.wd0 = sv_fd.wd0.copy()
        sv_id.joint_accelerations = sv_fd.joint_accelerations.copy()

        # Compute inverse dynamics
        F0, T0, tau = Dynamics.r_ne(lp, sv_id)

        # Store inverse dynamics results
        for i in range(lp.num_joints):
            id_torque_history[i].append(tau[i])

        # Integrate
        sv = Dynamics.int_eu(sv, dt)

        # Print progress
        if (step + 1) % (steps // 10) == 0:
            print(f"  Progress: {(step+1)/steps*100:.1f}%")

    print("\nSimulation complete!")

    # Convert to numpy arrays
    time_array = np.array(time_history)
    fd_torque_array = np.array(fd_torque_history)  # Shape: (num_joints, num_steps)
    id_torque_array = np.array(id_torque_history)  # Shape: (num_joints, num_steps)
    
    # Transpose to match plotting expectations
    fd_torque_array = fd_torque_array.T  # Shape: (num_steps, num_joints)
    id_torque_array = id_torque_array.T  # Shape: (num_steps, num_joints)

    # Compute error statistics
    print("\n" + "="*50)
    print("Error Statistics (Forward vs Inverse)")
    print("="*50)
    for i in range(lp.num_joints):
        error = fd_torque_array[:, i] - id_torque_array[:, i]
        print(f"\nJoint {i+1}:")
        print(f"  Max error:    {np.max(np.abs(error)):.6f} Nm")
        print(f"  Mean error:   {np.mean(np.abs(error)):.6f} Nm")
        print(f"  RMSE:         {np.sqrt(np.mean(error**2)):.6f} Nm")

    # Test inverse dynamics for prescribed motion
    print("\n" + "="*50)
    print("Test: Computing Torques for Prescribed Motion")
    print("="*50)

    # Reset state
    sv = SpaceDynState()
    sv.initialize(lp.num_links, lp.num_joints)
    sv.base_position = np.array([0.0, 0.0, 0.0])

    # Prescribed motion: sinusoidal joint angles
    t_test = np.linspace(0, 2*np.pi, 100)
    q_prescribed = np.column_stack([
        0.5 * np.sin(t_test),      # Joint 1
        0.3 * np.sin(2*t_test + np.pi/4)  # Joint 2
    ])

    # Compute velocities and accelerations
    qd_prescribed = np.column_stack([
        0.5 * np.cos(t_test),
        0.3 * 2 * np.cos(2*t_test + np.pi/4)
    ])

    qdd_prescribed = np.column_stack([
        -0.5 * np.sin(t_test),
        -0.3 * 4 * np.sin(2*t_test + np.pi/4)
    ])

    # Compute required torques
    required_torques = []

    for i in range(len(t_test)):
        sv.joint_angles = q_prescribed[i, :]
        sv.joint_velocities = qd_prescribed[i, :]
        sv.joint_accelerations = qdd_prescribed[i, :]

        # Compute kinematics
        sv = CoordinateTransforms.calc_aa(lp, sv)
        sv = Kinematics.calc_pos(lp, sv)
        sv = Kinematics.calc_vel(lp, sv)

        # Compute inverse dynamics
        _, _, tau = Dynamics.r_ne(lp, sv)
        required_torques.append(tau)

    required_torques = np.array(required_torques)

    # Note: In space (zero gravity), torques for prescribed motion are negligible
    # since we're only overcoming inertial effects
    print(f"\nComputed torques for sinusoidal motion:")
    print(f"  Joint 1 torque range: [{np.min(required_torques[:, 0]):.6f}, "
          f"{np.max(required_torques[:, 0]):.6f}] Nm")
    print(f"  Joint 2 torque range: [{np.min(required_torques[:, 1]):.6f}, "
          f"{np.max(required_torques[:, 1]):.6f}] Nm")
    print(f"  (Note: Torques are small due to zero gravity and light arm)")

    # Plot results
    plot_comparison(time_array, fd_torque_array, id_torque_array,
                   t_test, q_prescribed, qdd_prescribed, required_torques)


def plot_comparison(time_array, fd_torques, id_torques,
                   t_test, q_test, qdd_test, required_torques):
    """Plot comparison results."""
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle("Inverse Dynamics Demonstration", fontsize=14)

    # Joint 1: FD vs ID
    ax = axes[0, 0]
    ax.plot(time_array, fd_torques[:, 0], label='Forward Dynamics', linewidth=2)
    ax.plot(time_array, id_torques[:, 0], '--', label='Inverse Dynamics', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Torque [Nm]')
    ax.set_title('Joint 1: Forward vs Inverse Dynamics')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Joint 2: FD vs ID
    ax = axes[0, 1]
    ax.plot(time_array, fd_torques[:, 1], label='Forward Dynamics', linewidth=2)
    ax.plot(time_array, id_torques[:, 1], '--', label='Inverse Dynamics', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Torque [Nm]')
    ax.set_title('Joint 2: Forward vs Inverse Dynamics')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Error Joint 1
    ax = axes[1, 0]
    error1 = fd_torques[:, 0] - id_torques[:, 0]
    ax.plot(time_array, error1, linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Torque Error [Nm]')
    ax.set_title('Joint 1: Torque Error')
    ax.axhline(0, color='r', linestyle='--', alpha=0.5)
    ax.grid(True, alpha=0.3)

    # Error Joint 2
    ax = axes[1, 1]
    error2 = fd_torques[:, 1] - id_torques[:, 1]
    ax.plot(time_array, error2, linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Torque Error [Nm]')
    ax.set_title('Joint 2: Torque Error')
    ax.axhline(0, color='r', linestyle='--', alpha=0.5)
    ax.grid(True, alpha=0.3)

    # Prescribed motion angles
    ax = axes[2, 0]
    ax.plot(t_test, q_test[:, 0] * 180/np.pi, label='Joint 1', linewidth=2)
    ax.plot(t_test, q_test[:, 1] * 180/np.pi, label='Joint 2', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Angle [deg]')
    ax.set_title('Prescribed Motion: Joint Angles')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Required torques for prescribed motion
    ax = axes[2, 1]
    ax.plot(t_test, required_torques[:, 0], label='Joint 1', linewidth=2)
    ax.plot(t_test, required_torques[:, 1], label='Joint 2', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Torque [Nm]')
    ax.set_title('Required Torques for Prescribed Motion')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("/home/toby/Code/PySpaceDyn/examples/example_04_inverse_dynamics.png")
    print(f"\nPlot saved to: examples/example_04_inverse_dynamics.png")
    # plt.show()


if __name__ == "__main__":
    main()
