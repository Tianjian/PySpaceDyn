"""
Example 02: Space robot kinematics

Demonstrates forward and inverse kinematics for a space robot.
"""

import numpy as np
import matplotlib.pyplot as plt
from spacedyn import ModelParameters, SpaceDynState, Kinematics, CoordinateTransforms
from spacedyn.models import create_free_flying_robot
from spacedyn.utils import plot_trajectory, plot_joint_angles


def main():
    """Run space robot kinematics demonstration."""
    print("=== Space Robot Kinematics Demo ===\n")

    # Create free-flying robot model
    lp = create_free_flying_robot()
    print(f"Created free-flying robot with {lp.num_links} links")

    # Initialize state
    sv = SpaceDynState()
    sv.initialize(lp.num_links, lp.num_joints)

    # Set initial configuration
    sv.base_position = np.array([0.0, 0.0, 0.0])
    sv.base_orientation = np.eye(3)  # Identity orientation

    # Joint angles for different poses
    poses = [
        np.array([0.0, 0.0]),        # Home pose
        np.array([np.pi/4, 0.0]),    # Shoulder raised
        np.array([np.pi/4, np.pi/4]), # Arm extended
        np.array([-np.pi/6, np.pi/2]), # Arm up and folded
        np.array([0.0, -np.pi/3]),   # Arm down
    ]

    print("\nComputing forward kinematics for different poses...")

    ee_positions = []
    ee_orientations = []

    for i, angles in enumerate(poses):
        sv.joint_angles = angles

        # Compute kinematics
        sv = CoordinateTransforms.calc_aa(lp, sv)
        sv = Kinematics.calc_pos(lp, sv)

        # Get end effector pose
        pos, ori = Kinematics.f_kin_e(lp, sv, lp.num_links - 1)

        ee_positions.append(pos)
        ee_orientations.append(ori)

        # Convert to RPY for display
        rpy = CoordinateTransforms.dc2rpy(ori)
        print(f"\nPose {i+1}:")
        angles_deg = angles * 180/np.pi
        print(f"  Joint angles: [{angles_deg[0]:.1f}, {angles_deg[1]:.1f}] deg")
        print(f"  EE position: [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}] m")
        print(f"  EE RPY:      [{rpy[0]*180/np.pi:.1f}, {rpy[1]*180/np.pi:.1f}, {rpy[2]*180/np.pi:.1f}] deg")

    # Inverse kinematics demo
    print("\n" + "="*50)
    print("Inverse Kinematics Demo")
    print("="*50)

    # Target position
    target_pos = np.array([0.8, 0.5, 0.0])
    target_ori = np.eye(3)  # Default orientation (identity)
    print(f"\nTarget position: [{target_pos[0]:.2f}, {target_pos[1]:.2f}, {target_pos[2]:.2f}] m")

    # Initial guess
    sv.joint_angles = np.array([0.5, 0.5])

    # Solve inverse kinematics
    q_solution = Kinematics.i_kine(
        lp, sv, target_pos, target_ori,
        ee_index=lp.num_links - 1,
        max_iter=100,
        tol=1e-4,
        damping=0.01
    )

    print(f"\nSolution joint angles: {q_solution * 180/np.pi} deg")

    # Verify solution
    sv.joint_angles = q_solution
    sv = CoordinateTransforms.calc_aa(lp, sv)
    sv = Kinematics.calc_pos(lp, sv)
    pos_verify, _ = Kinematics.f_kin_e(lp, sv, lp.num_links - 1)

    print(f"Actual EE position: [{pos_verify[0]:.3f}, {pos_verify[1]:.3f}, {pos_verify[2]:.3f}] m")
    print(f"Position error: {np.linalg.norm(target_pos - pos_verify):.6f} m")

    # Jacobian demo
    print("\n" + "="*50)
    print("Jacobian Demo")
    print("="*50)

    sv.joint_angles = np.array([0.5, 0.3])
    sv = CoordinateTransforms.calc_aa(lp, sv)
    sv = Kinematics.calc_pos(lp, sv)

    J_v, J_w = Kinematics.calc_je(lp, sv, lp.num_links - 1)

    print(f"\nConfiguration: {sv.joint_angles * 180/np.pi} deg")
    print(f"\nTranslational Jacobian J_v:")
    print(J_v)
    print(f"\nRotational Jacobian J_w:")
    print(J_w)

    # Joint space velocities from Cartesian velocity
    v_cartesian = np.array([0.1, 0.0, 0.0])  # 0.1 m/s in X direction
    q_dot = np.linalg.pinv(J_v) @ v_cartesian
    print(f"\nCartesian velocity: {v_cartesian} m/s")
    print(f"Joint space velocities: {q_dot} rad/s")

    # Plot results
    plot_results(poses, ee_positions, ee_orientations)


def plot_results(poses, ee_positions, ee_orientations):
    """Plot kinematics results."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Space Robot Kinematics", fontsize=14)

    # EE positions in 3D
    ax = fig.add_subplot(2, 2, 1, projection='3d')
    pos_array = np.array(ee_positions)
    ax.scatter(pos_array[:, 0], pos_array[:, 1], pos_array[:, 2], s=100, c=range(len(poses)), cmap='viridis')
    for i, pos in enumerate(pos_array):
        ax.text(pos[0], pos[1], pos[2], f"P{i+1}", fontsize=8)
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Z [m]')
    ax.set_title('End Effector Positions')

    # Joint angles for each pose
    ax = axes[0, 1]
    pose_array = np.array(poses)
    x = np.arange(len(poses))
    width = 0.35
    ax.bar(x - width/2, pose_array[:, 0] * 180/np.pi, width, label='Shoulder')
    ax.bar(x + width/2, pose_array[:, 1] * 180/np.pi, width, label='Elbow')
    ax.set_xlabel('Pose')
    ax.set_ylabel('Angle [deg]')
    ax.set_title('Joint Angles for Each Pose')
    ax.set_xticks(x)
    ax.set_xticklabels([f'P{i+1}' for i in range(len(poses))])
    ax.legend()
    ax.grid(True, alpha=0.3)

    # EE RPY angles
    ax = axes[1, 0]
    rpy_array = np.array([CoordinateTransforms.dc2rpy(ori) for ori in ee_orientations])
    ax.plot(range(len(poses)), rpy_array[:, 0] * 180/np.pi, 'o-', label='Roll', linewidth=2)
    ax.plot(range(len(poses)), rpy_array[:, 1] * 180/np.pi, 's-', label='Pitch', linewidth=2)
    ax.plot(range(len(poses)), rpy_array[:, 2] * 180/np.pi, '^-', label='Yaw', linewidth=2)
    ax.set_xlabel('Pose')
    ax.set_ylabel('Angle [deg]')
    ax.set_title('End Effector Orientation (RPY)')
    ax.set_xticks(range(len(poses)))
    ax.set_xticklabels([f'P{i+1}' for i in range(len(poses))])
    ax.legend()
    ax.grid(True, alpha=0.3)

    # EE position components
    ax = axes[1, 1]
    ax.plot(range(len(poses)), pos_array[:, 0], 'o-', label='X', linewidth=2)
    ax.plot(range(len(poses)), pos_array[:, 1], 's-', label='Y', linewidth=2)
    ax.plot(range(len(poses)), pos_array[:, 2], '^-', label='Z', linewidth=2)
    ax.set_xlabel('Pose')
    ax.set_ylabel('Position [m]')
    ax.set_title('End Effector Position Components')
    ax.set_xticks(range(len(poses)))
    ax.set_xticklabels([f'P{i+1}' for i in range(len(poses))])
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("/home/toby/Code/PySpaceDyn/examples/example_02_kinematics.png")
    print(f"\nPlot saved to: examples/example_02_kinematics.png")
    # plt.show()


if __name__ == "__main__":
    main()
