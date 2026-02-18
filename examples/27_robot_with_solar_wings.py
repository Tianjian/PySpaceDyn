"""
Example 27: Space Robot with Solar Wings

Demonstrates a complete space robot with manipulator arm and solar wings.
Shows coupled dynamics, reaction space control, and manipulation tasks.
"""

import numpy as np
import matplotlib.pyplot as plt
from spacedyn.models import (
    SolarWingConfig,
    ManipulatorConfig,
    create_space_robot_with_solar_wings
)
from spacedyn.mujoco import SolarArrayVisualization
from spacedyn.control import ReactionSpaceController


def example_space_robot():
    """Example: Complete space robot with solar wings"""
    
    print("=" * 60)
    print("Example 27: Space Robot with Solar Wings")
    print("=" * 60)
    
    # Create solar wings
    left_wing = SolarWingConfig(
        position=np.array([-1.5, 0, 0]),
        axis="left",
        num_panels=2,
        panel_length=5.0,
        panel_width=2.0,
        panel_thickness=0.02,
        material_density=2700.0,
        elastic_modulus=69e9,
        efficiency=0.28,
        deployment_angle=np.pi,
        max_deployment_angle=np.pi
    )
    
    right_wing = SolarWingConfig(
        position=np.array([1.5, 0, 0]),
        axis="right",
        num_panels=2,
        panel_length=5.0,
        panel_width=2.0,
        panel_thickness=0.02,
        material_density=2700.0,
        elastic_modulus=69e9,
        efficiency=0.28,
        deployment_angle=np.pi,
        max_deployment_angle=np.pi
    )
    
    # Create manipulator
    manipulator = ManipulatorConfig(
        num_joints=7,
        link_lengths=[0.5, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1],
        link_masses=[5.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.5],
        joint_types=['R'] * 7,
        gripper_type="parallel",
        gripper_force=50.0,
        gripper_mass=1.0
    )
    
    # Create space robot
    robot = create_space_robot_with_solar_wings(
        body_mass=150.0,
        body_size=[1.5, 1.0, 1.0],
        left_wing=left_wing,
        right_wing=right_wing,
        manipulator=manipulator
    )
    
    print(f"\nSpace Robot Configuration:")
    print(f"  Body mass: {robot.total_mass - left_wing.get_total_mass() - right_wing.get_total_mass() - manipulator.get_total_mass():.1f} kg")
    print(f"  Wings mass: {left_wing.get_total_mass() + right_wing.get_total_mass():.1f} kg")
    print(f"  Manipulator mass: {manipulator.get_total_mass():.1f} kg")
    print(f"  Total mass: {robot.total_mass:.1f} kg")
    print(f"  Manipulator DOF: {manipulator.num_joints}")
    print(f"  Max reach: {sum(manipulator.link_lengths):.1f} m")
    print(f"  Total power: {2 * left_wing.num_panels * left_wing.panel_length * left_wing.panel_width * 1361 * left_wing.efficiency / 1000:.1f} kW")
    
    # Base inertia (simplified)
    base_inertia = np.diag([100.0, 150.0, 100.0])  # kg·m²
    
    # Create reaction space controller
    reaction_ctrl = ReactionSpaceController(
        manipulator=manipulator,
        base_inertia=base_inertia
    )
    
    print(f"\nReaction Space Controller:")
    print(f"  Base inertia: {np.diag(base_inertia)} kg·m²")
    print(f"  Null space enabled: {True}")
    
    # Simulate manipulation task
    print(f"\nSimulating manipulation task...")
    
    dt = 0.01
    duration = 60
    time = np.arange(0, duration, dt)
    num_steps = len(time)
    
    # Joint trajectory (reach and return)
    q = np.zeros((num_steps, manipulator.num_joints))
    dq = np.zeros((num_steps, manipulator.num_joints))
    
    # Target trajectory
    for i, t in enumerate(time):
        if t < 20:
            # Reach out
            progress = t / 20
            q[i, 0] = progress * np.pi/2  # Shoulder
            q[i, 1] = progress * np.pi/4  # Roll
            q[i, 2] = progress * np.pi/3  # Yaw
        elif t < 40:
            # Hold
            q[i, :] = q[int(20/dt), :]
        else:
            # Return
            progress = (t - 40) / 20
            q[i, :] = q[int(40/dt), :] * (1 - progress)
        
        # Compute velocities
        if i > 0:
            dq[i, :] = (q[i, :] - q[i-1, :]) / dt
    
    # Compute reaction-aware control
    tau = np.zeros((num_steps, manipulator.num_joints))
    base_reaction = np.zeros((num_steps, 3))
    
    for i in range(num_steps):
        # Simplified Jacobian (7-DOF arm)
        J = np.random.randn(3, manipulator.num_joints) * 0.1
        
        # Target position
        x_target = np.array([1.0, 0.5, 0.5])
        R_target = np.eye(3)
        
        # Compute control
        tau[i, :] = reaction_ctrl.compute_reaction_aware_torque(
            q=q[i, :],
            dq=dq[i, :],
            x_target=x_target,
            R_target=R_target,
            J=J,
            J_dot=np.zeros_like(J)
        )
        
        # Compute base reaction (simplified)
        base_reaction[i, :] = J @ tau[i, :] * 0.01
    
    # Compute power generation
    sun_vector = np.array([1.0, 0, 0])
    power = np.zeros(num_steps)
    
    for i in range(num_steps):
        left_power = left_wing.get_power_output(sun_vector, np.eye(3), np.pi)
        right_power = right_wing.get_power_output(sun_vector, np.eye(3), np.pi)
        power[i] = left_power + right_power
    
    # Statistics
    max_reaction = np.max(np.linalg.norm(base_reaction, axis=1))
    avg_reaction = np.mean(np.linalg.norm(base_reaction, axis=1))
    
    print(f"\nReaction Statistics:")
    print(f"  Max base reaction torque: {max_reaction:.3f} Nm")
    print(f"  Avg base reaction torque: {avg_reaction:.3f} Nm")
    print(f"  Max joint torque: {np.max(np.abs(tau)):.2f} Nm")
    
    # Create visualizations
    viz = SolarArrayVisualization()
    
    # Joint trajectories
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    axes = axes.flatten()
    
    for j in range(manipulator.num_joints):
        axes[j].plot(time, q[:, j], 'b-', linewidth=1.5)
        axes[j].set_xlabel('Time [s]', fontsize=10)
        axes[j].set_ylabel('Angle [rad]', fontsize=10)
        axes[j].set_title(f'Joint {j+1}', fontsize=11, fontweight='bold')
        axes[j].grid(True, alpha=0.3)
    
    plt.suptitle('Manipulator Joint Trajectories', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('example_27_joint_trajectories.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Joint velocities
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    axes = axes.flatten()
    
    for j in range(manipulator.num_joints):
        axes[j].plot(time, np.degrees(dq[:, j]), 'r-', linewidth=1.5)
        axes[j].set_xlabel('Time [s]', fontsize=10)
        axes[j].set_ylabel('Velocity [deg/s]', fontsize=10)
        axes[j].set_title(f'Joint {j+1}', fontsize=11, fontweight='bold')
        axes[j].grid(True, alpha=0.3)
    
    plt.suptitle('Manipulator Joint Velocities', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('example_27_joint_velocities.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Base reaction torque
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(time, base_reaction[:, 0], 'r-', linewidth=1.5, label='Rx')
    ax.plot(time, base_reaction[:, 1], 'g-', linewidth=1.5, label='Ry')
    ax.plot(time, base_reaction[:, 2], 'b-', linewidth=1.5, label='Rz')
    ax.set_xlabel('Time [s]', fontsize=11)
    ax.set_ylabel('Torque [Nm]', fontsize=11)
    ax.set_title('Base Reaction Torque', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    plt.tight_layout()
    plt.savefig('example_27_base_reaction.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Power during manipulation
    viz.plot_power_generation(
        time,
        power,
        save_path='example_27_power_manipulation.png'
    )
    
    # Mass breakdown
    masses = {
        'Body': robot.total_mass - left_wing.get_total_mass() - right_wing.get_total_mass() - manipulator.get_total_mass(),
        'Left Wing': left_wing.get_total_mass(),
        'Right Wing': right_wing.get_total_mass(),
        'Manipulator': manipulator.get_total_mass()
    }
    viz.plot_mass_breakdown(masses, save_path='example_27_mass_breakdown.png')
    
    print(f"\nGenerated visualizations:")
    print(f"  - example_27_joint_trajectories.png")
    print(f"  - example_27_joint_velocities.png")
    print(f"  - example_27_base_reaction.png")
    print(f"  - example_27_power_manipulation.png")
    print(f"  - example_27_mass_breakdown.png")


def example_workspace_analysis():
    """Example: Manipulator workspace analysis"""
    
    print("\n" + "=" * 60)
    print("Workspace Analysis Demo")
    print("=" * 60)
    
    manipulator = ManipulatorConfig(
        num_joints=7,
        link_lengths=[0.5, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1],
        link_masses=[5.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.5],
        joint_types=['R'] * 7
    )
    
    print(f"\nManipulator Configuration:")
    print(f"  DOF: {manipulator.num_joints}")
    print(f"  Total length: {sum(manipulator.link_lengths):.2f} m")
    print(f"  Total mass: {manipulator.get_total_mass():.1f} kg")
    
    # Forward kinematics (simplified)
    def forward_kinematics(q):
        """Compute end-effector position"""
        x, y, z = 0.0, 0.0, 0.0
        R = np.eye(3)
        
        # Shoulder position
        pos = np.array([0.5, 0, 0.5])
        
        for i in range(min(3, manipulator.num_joints)):
            angle = q[i]
            link_len = manipulator.link_lengths[i]
            
            if i == 0:  # Shoulder pitch
                y += link_len * np.sin(angle)
                z += link_len * np.cos(angle)
            elif i == 1:  # Shoulder roll
                x += link_len * np.sin(angle)
            else:  # Shoulder yaw
                x += link_len * np.cos(angle) * np.sin(q[0])
                y += link_len * np.cos(q[0]) * np.sin(angle)
        
        return pos + np.array([x, y, z])
    
    # Sample workspace
    print(f"\nSampling workspace...")
    num_samples = 5000
    positions = np.zeros((num_samples, 3))
    
    for i in range(num_samples):
        q = np.random.uniform(-np.pi/2, np.pi/2, manipulator.num_joints)
        positions[i, :] = forward_kinematics(q)
    
    # Plot workspace
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].scatter(positions[:, 0], positions[:, 1], alpha=0.3, s=5)
    axes[0].set_xlabel('X [m]', fontsize=11)
    axes[0].set_ylabel('Y [m]', fontsize=11)
    axes[0].set_title('Workspace (XY)', fontsize=11, fontweight='bold')
    axes[0].axis('equal')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].scatter(positions[:, 0], positions[:, 2], alpha=0.3, s=5)
    axes[1].set_xlabel('X [m]', fontsize=11)
    axes[1].set_ylabel('Z [m]', fontsize=11)
    axes[1].set_title('Workspace (XZ)', fontsize=11, fontweight='bold')
    axes[1].axis('equal')
    axes[1].grid(True, alpha=0.3)
    
    axes[2].scatter(positions[:, 1], positions[:, 2], alpha=0.3, s=5)
    axes[2].set_xlabel('Y [m]', fontsize=11)
    axes[2].set_ylabel('Z [m]', fontsize=11)
    axes[2].set_title('Workspace (YZ)', fontsize=11, fontweight='bold')
    axes[2].axis('equal')
    axes[2].grid(True, alpha=0.3)
    
    plt.suptitle('Manipulator Workspace', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('example_27_workspace.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Compute workspace statistics
    workspace_radius = np.max(np.linalg.norm(positions, axis=1))
    workspace_volume = 4/3 * np.pi * workspace_radius**3
    
    print(f"\nWorkspace Statistics:")
    print(f"  Max reach: {workspace_radius:.2f} m")
    print(f"  Estimated volume: {workspace_volume:.2f} m³")
    print(f"  X range: [{positions[:, 0].min():.2f}, {positions[:, 0].max():.2f}] m")
    print(f"  Y range: [{positions[:, 1].min():.2f}, {positions[:, 1].max():.2f}] m")
    print(f"  Z range: [{positions[:, 2].min():.2f}, {positions[:, 2].max():.2f}] m")
    
    print(f"\nGenerated visualization:")
    print(f"  - example_27_workspace.png")


if __name__ == '__main__':
    example_space_robot()
    example_workspace_analysis()
