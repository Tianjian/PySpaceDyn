"""
Example 06: LQR Control

Demonstrates Linear Quadratic Regulator (LQR) control for a space robot.
"""

import numpy as np
import matplotlib.pyplot as plt
from spacedyn import ModelParameters, SpaceDynState, Kinematics, Dynamics, CoordinateTransforms
from spacedyn.control import LQRController
from spacedyn.models import create_simple_2link_model


def linearize_dynamics(lp: ModelParameters, sv: SpaceDynState, gravity: np.ndarray) -> tuple:
    """Linearize dynamics around an operating point.

    Args:
        lp: Model parameters
        sv: State at operating point
        gravity: Gravity vector

    Returns:
        A, B: Linearized state and control matrices
    """
    num_q = lp.num_joints

    # State vector: [joint_angles, joint_velocities]
    # Control input: joint_torques

    # Small perturbation for numerical differentiation
    epsilon = 1e-6

    # Compute operating point
    q0 = sv.joint_angles.copy()
    qd0 = sv.joint_velocities.copy()

    # Compute A matrix (state derivatives with respect to state)
    A = np.zeros((2 * num_q, 2 * num_q))

    # dq/dt = qd (identity in upper right block)
    A[:num_q, num_q:] = np.eye(num_q)

    # Compute baseline dynamics
    sv_base = sv.copy()
    sv_base = CoordinateTransforms.calc_aa(lp, sv_base)
    sv_base = Kinematics.calc_pos(lp, sv_base)
    sv_base = Kinematics.calc_vel(lp, sv_base)
    sv_base = Dynamics.f_dyn(lp, sv_base, gravity)
    qdd_base = sv_base.joint_accelerations.copy()

    # dqd/dt = f(q, qd, tau)
    for i in range(2 * num_q):
        state_pert = np.zeros(2 * num_q)
        state_pert[i] = epsilon

        # Perturb state
        sv_pert = sv.copy()
        sv_pert.joint_angles = q0 + state_pert[:num_q]
        sv_pert.joint_velocities = qd0 + state_pert[num_q:]

        # Compute forward dynamics (zero torques for A matrix)
        sv_pert = CoordinateTransforms.calc_aa(lp, sv_pert)
        sv_pert = Kinematics.calc_pos(lp, sv_pert)
        sv_pert = Kinematics.calc_vel(lp, sv_pert)
        sv_pert = Dynamics.f_dyn(lp, sv_pert, gravity)

        # Extract qdd
        qdd_pert = sv_pert.joint_accelerations.copy()

        # Numerical derivative
        A[num_q:, i] = (qdd_pert - qdd_base) / epsilon

    # Compute B matrix (state derivatives with respect to control)
    B = np.zeros((2 * num_q, num_q))

    for i in range(num_q):
        control_pert = np.zeros(num_q)
        control_pert[i] = epsilon

        # Perturb control
        sv_pert = sv.copy()
        sv_pert.joint_torques = control_pert

        # Compute forward dynamics
        sv_pert = CoordinateTransforms.calc_aa(lp, sv_pert)
        sv_pert = Kinematics.calc_pos(lp, sv_pert)
        sv_pert = Kinematics.calc_vel(lp, sv_pert)
        sv_pert = Dynamics.f_dyn(lp, sv_pert, gravity)

        # Extract qdd
        qdd_pert = sv_pert.joint_accelerations.copy()

        # Numerical derivative
        B[num_q:, i] = (qdd_pert - qdd_base) / epsilon

    return A, B


def main():
    """Run LQR control demonstration."""
    print("=== LQR Control Demonstration ===\n")

    # Create model
    lp = create_simple_2link_model()
    print(f"Created model with {lp.num_links} links and {lp.num_joints} joints")

    # Initialize state
    sv = SpaceDynState()
    sv.initialize(lp.num_links, lp.num_joints)
    sv.base_position = np.array([0.0, 0.0, 0.0])

    # Operating point (upright position)
    q_operating = np.array([0.0, 0.0])
    qd_operating = np.array([0.0, 0.0])

    sv.joint_angles = q_operating
    sv.joint_velocities = qd_operating

    print("\n" + "="*50)
    print("Linearizing Dynamics")
    print("="*50)
    print(f"Operating point: angles={q_operating*180/np.pi} deg, velocities={qd_operating} rad/s")

    # Linearize dynamics
    gravity = np.array([0.0, 0.0, 0.0])  # Zero gravity for space robot
    A, B = linearize_dynamics(lp, sv, gravity)

    print(f"\nLinearized system dimensions:")
    print(f"  State matrix A: {A.shape}")
    print(f"  Control matrix B: {B.shape}")

    # Design LQR controller
    print("\n" + "="*50)
    print("Designing LQR Controller")
    print("="*50)

    # State and control cost matrices
    Q = np.eye(2 * lp.num_joints)  # State cost
    R = 0.01 * np.eye(lp.num_joints)  # Control cost

    print(f"\nCost matrices:")
    print(f"  Q (state cost): diagonal values = {np.diag(Q)}")
    print(f"  R (control cost): diagonal values = {np.diag(R)}")

    # Create LQR controller
    lqr = LQRController(A, B, Q, R)

    print(f"\nLQR gain matrix K:")
    print(lqr.K)
    print(f"  K shape: {lqr.K.shape}")

    # Test 1: Regulation to origin
    print("\n" + "="*50)
    print("Test 1: Regulation to Origin")
    print("="*50)

    # Initial condition (perturbed from operating point)
    sv = SpaceDynState()
    sv.initialize(lp.num_links, lp.num_joints)
    sv.base_position = np.array([0.0, 0.0, 0.0])
    sv.joint_angles = np.array([np.pi/4, np.pi/6])
    sv.joint_velocities = np.array([0.1, -0.1])

    initial_state = np.concatenate([sv.joint_angles - q_operating, sv.joint_velocities - qd_operating])
    print(f"\nInitial state (perturbation):")
    print(f"  Joint angles: {sv.joint_angles*180/np.pi} deg")
    print(f"  Joint velocities: {sv.joint_velocities} rad/s")

    # Simulation parameters
    dt = 0.001
    T_reg = 5.0
    steps_reg = int(T_reg / dt)

    # Storage
    time_reg = []
    state_reg = []
    control_reg = []

    print(f"\nRunning regulation simulation for {T_reg} seconds...")

    for step in range(steps_reg):
        t = step * dt
        time_reg.append(t)

        # Current state (deviation from operating point)
        state = np.concatenate([sv.joint_angles - q_operating, sv.joint_velocities - qd_operating])
        state_reg.append(state)

        # LQR control
        u = lqr.control(state)
        sv.joint_torques = u
        control_reg.append(u)

        # Integrate (f_dyn_rk includes kinematics computation internally)
        sv = Dynamics.f_dyn_rk(lp, sv, dt, gravity)

        # Progress
        if (step + 1) % (steps_reg // 10) == 0:
            print(f"  Progress: {(step+1)/steps_reg*100:.1f}%")

    print("\nRegulation simulation complete!")

    # Compute settling time
    state_reg = np.array(state_reg)
    final_error = np.linalg.norm(state_reg[-1, :lp.num_joints])
    print(f"\nFinal position error: {np.degrees(final_error):.3f} deg")

    # Test 2: Setpoint tracking
    print("\n" + "="*50)
    print("Test 2: Setpoint Tracking")
    print("="*50)

    # Reset state
    sv = SpaceDynState()
    sv.initialize(lp.num_links, lp.num_joints)
    sv.base_position = np.array([0.0, 0.0, 0.0])
    sv.joint_angles = np.array([0.0, 0.0])
    sv.joint_velocities = np.array([0.0, 0.0])

    # Target setpoint
    q_target = np.array([np.pi/3, np.pi/4])
    qd_target = np.array([0.0, 0.0])

    print(f"\nTarget setpoint:")
    print(f"  Joint angles: {q_target*180/np.pi} deg")

    # Simulation parameters
    T_track = 3.0
    steps_track = int(T_track / dt)

    # Storage
    time_track = []
    state_track = []
    target_track = []
    control_track = []

    print(f"\nRunning setpoint tracking simulation for {T_track} seconds...")

    for step in range(steps_track):
        t = step * dt
        time_track.append(t)

        # Current state
        state = np.concatenate([sv.joint_angles - q_operating, sv.joint_velocities - qd_operating])
        state_track.append(state)

        # Target state
        target = np.concatenate([q_target - q_operating, qd_target - qd_operating])
        target_track.append(target)

        # LQR control (track target)
        u = lqr.control(state, target_state=target)
        sv.joint_torques = u
        control_track.append(u)

        # Integrate
        sv = Dynamics.f_dyn_rk(lp, sv, dt, gravity)

        # Progress
        if (step + 1) % (steps_track // 10) == 0:
            print(f"  Progress: {(step+1)/steps_track*100:.1f}%")

    print("\nSetpoint tracking simulation complete!")

    # Compute tracking performance
    state_track = np.array(state_track)
    target_track = np.array(target_track)
    final_error = np.linalg.norm(state_track[-1, :lp.num_joints] - target_track[-1, :lp.num_joints])
    print(f"\nFinal tracking error: {np.degrees(final_error):.3f} deg")

    # Plot results
    plot_results(np.array(time_reg), np.array(state_reg), np.array(control_reg),
                np.array(time_track), np.array(state_track), np.array(target_track),
                np.array(control_track), q_operating, qd_operating)


def plot_results(time_reg, state_reg, control_reg,
                time_track, state_track, target_track, control_track,
                q_operating, qd_operating):
    """Plot LQR control results."""
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle("LQR Control Demonstration", fontsize=14)

    # Regulation: Joint angles
    ax = axes[0, 0]
    ax.plot(time_reg, np.degrees(state_reg[:, 0]), label='Joint 1', linewidth=2)
    ax.plot(time_reg, np.degrees(state_reg[:, 1]), label='Joint 2', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Angle [deg]')
    ax.set_title('Regulation: Joint Angles')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Regulation: Joint velocities
    ax = axes[1, 0]
    ax.plot(time_reg, state_reg[:, 2], label='Joint 1', linewidth=2)
    ax.plot(time_reg, state_reg[:, 3], label='Joint 2', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Velocity [rad/s]')
    ax.set_title('Regulation: Joint Velocities')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Regulation: Control inputs
    ax = axes[2, 0]
    ax.plot(time_reg, control_reg[:, 0], label='Joint 1', linewidth=2)
    ax.plot(time_reg, control_reg[:, 1], label='Joint 2', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Torque [Nm]')
    ax.set_title('Regulation: Control Torques')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Tracking: Joint angles
    ax = axes[0, 1]
    ax.plot(time_track, np.degrees(state_track[:, 0]), label='Actual J1', linewidth=2)
    ax.plot(time_track, np.degrees(state_track[:, 1]), label='Actual J2', linewidth=2)
    ax.plot(time_track, np.degrees(target_track[:, 0]), '--', label='Target J1', linewidth=2)
    ax.plot(time_track, np.degrees(target_track[:, 1]), '--', label='Target J2', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Angle [deg]')
    ax.set_title('Setpoint Tracking: Joint Angles')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Tracking: Joint velocities
    ax = axes[1, 1]
    ax.plot(time_track, state_track[:, 2], label='Actual J1', linewidth=2)
    ax.plot(time_track, state_track[:, 3], label='Actual J2', linewidth=2)
    ax.plot(time_track, target_track[:, 2], '--', label='Target J1', linewidth=2)
    ax.plot(time_track, target_track[:, 3], '--', label='Target J2', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Velocity [rad/s]')
    ax.set_title('Setpoint Tracking: Joint Velocities')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Tracking: Control inputs
    ax = axes[2, 1]
    ax.plot(time_track, control_track[:, 0], label='Joint 1', linewidth=2)
    ax.plot(time_track, control_track[:, 1], label='Joint 2', linewidth=2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Torque [Nm]')
    ax.set_title('Setpoint Tracking: Control Torques')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("/home/toby/Code/PySpaceDyn/examples/example_06_lqr_control.png")
    print(f"\nPlot saved to: examples/example_06_lqr_control.png")
    # plt.show()


if __name__ == "__main__":
    main()
