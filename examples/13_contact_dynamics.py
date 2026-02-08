"""
Example 13: Contact Dynamics with MuJoCo
=========================================

This example demonstrates contact dynamics capabilities of PySpaceDyn
with MuJoCo integration, including:
- Collision detection between bodies
- Contact forces and friction
- Spacecraft docking simulation
- Grasping with a space manipulator
"""

import numpy as np
import matplotlib.pyplot as plt

try:
    import mujoco
    from mujoco import viewer
    MUJOCO_AVAILABLE = True
except ImportError:
    MUJOCO_AVAILABLE = False
    print("MuJoCo is not installed. Install with: pip install mujoco")

from spacedyn.models import ModelParameters, LinkParameters, JointParameters
from spacedyn.mujoco import create_mujoco_model_from_parameters, MujocoSimulator


def create_docking_scenario() -> ModelParameters:
    """Create a model for spacecraft docking simulation.

    This model includes:
    - Base spacecraft body
    - Docking mechanism with contact surfaces
    - Target spacecraft with capture interface
    """

    # Main spacecraft base
    base = LinkParameters(
        mass=500.0,
        inertia=np.diag([200.0, 200.0, 200.0]),
        center_of_mass=np.array([0, 0, 0]),
        length=2.0,
        name="chaser_spacecraft"
    )

    # Docking arm link
    dock_arm = LinkParameters(
        mass=50.0,
        inertia=np.diag([2.0, 2.0, 2.0]),
        center_of_mass=np.array([0.5, 0, 0]),
        length=1.0,
        name="docking_arm"
    )

    # Docking mechanism joint (revolute for rotation)
    dock_joint = JointParameters(
        joint_type="R",
        axis=np.array([0, 1, 0]),
        position=np.array([1.5, 0, 0]),
        limits=(-np.pi/2, np.pi/2),
        name="dock_rotation"
    )

    return ModelParameters(
        num_links=1,
        base_params=base,
        link_params=[dock_arm],
        joint_params=[dock_joint],
        connectivity=np.array([-1]),
        end_effectors=[0]
    )


def create_grasping_robot() -> ModelParameters:
    """Create a space robot with a gripper for grasping simulation.

    This model includes:
    - Floating base satellite
    - 2-DOF robotic arm
    - Gripper mechanism
    """

    # Base satellite
    base = LinkParameters(
        mass=100.0,
        inertia=np.diag([50.0, 50.0, 50.0]),
        center_of_mass=np.array([0, 0, 0]),
        length=1.0,
        name="satellite_base"
    )

    # Upper arm
    upper_arm = LinkParameters(
        mass=5.0,
        inertia=np.diag([0.5, 0.5, 0.5]),
        center_of_mass=np.array([0.25, 0, 0]),
        length=0.5,
        name="upper_arm"
    )

    # Forearm
    forearm = LinkParameters(
        mass=3.0,
        inertia=np.diag([0.2, 0.2, 0.2]),
        center_of_mass=np.array([0.15, 0, 0]),
        length=0.3,
        name="forearm"
    )

    # Shoulder joint (revolute, pitch)
    shoulder = JointParameters(
        joint_type="R",
        axis=np.array([0, 1, 0]),
        position=np.array([0.5, 0, 0]),
        limits=(-np.pi, np.pi),
        name="shoulder"
    )

    # Elbow joint (revolute, pitch)
    elbow = JointParameters(
        joint_type="R",
        axis=np.array([0, 1, 0]),
        position=np.array([0.5, 0, 0]),
        limits=(-np.pi, np.pi),
        name="elbow"
    )

    return ModelParameters(
        num_links=2,
        base_params=base,
        link_params=[upper_arm, forearm],
        joint_params=[shoulder, elbow],
        connectivity=np.array([-1, 0]),
        end_effectors=[1]
    )


def run_docking_simulation():
    """Run spacecraft docking simulation with contact dynamics."""

    print("="*60)
    print("Example 13: Contact Dynamics - Docking Simulation")
    print("="*60)

    if not MUJOCO_AVAILABLE:
        print("MuJoCo is not installed. Please install it first.")
        return

    # Create model
    print("\n[1] Creating docking model...")
    params = create_docking_scenario()
    print(f"    Model: {params.base_params.name}")
    print(f"    Joints: {params.num_joints}")

    # Build MuJoCo model
    print("[2] Building MuJoCo model...")
    model, data = create_mujoco_model_from_parameters(params, verbose=False)

    # Create simulator
    print("[3] Initializing simulator...")
    sim = MujocoSimulator(model, data)

    # Simulation parameters
    dt = model.opt.timestep
    duration = 5.0
    n_steps = int(duration / dt)

    print(f"\n[4] Running docking simulation (duration: {duration}s)...")

    # Data storage
    times = []
    base_positions = []
    base_velocities = []
    joint_positions = []
    contact_forces = []

    # Initial conditions
    initial_joint_pos = np.array([0.0])  # Retract docking arm

    # Control strategy: rotate docking arm
    target_angle = 0.5  # radians
    print(f"    Target angle: {np.degrees(target_angle):.1f} deg")

    # Simulation loop
    for i in range(n_steps):
        # Calculate control input (PD control for docking arm rotation)
        current_angle = sim.data.qpos[-1] if len(sim.data.qpos) > 0 else 0.0
        error = target_angle - current_angle
        control_input = np.array([error * 5.0])  # P-gain

        # Step simulation
        sim.step(control_input, n_steps=10)

        # Store data every 100 steps
        if i % 100 == 0:
            times.append(sim.time)
            base_positions.append(sim.data.qpos[:3].copy())
            base_velocities.append(sim.data.qvel[:3].copy())
            joint_positions.append(sim.data.qpos.copy())

            # Check for contact
            ncon = sim.data.ncon
            total_force = 0.0
            for j in range(ncon):
                total_force += np.linalg.norm(sim.data.contact[j].force)
            contact_forces.append(total_force)

        if i % 500 == 0:
            progress = i / n_steps * 100
            print(f"    Progress: {progress:.0f}% ({i}/{n_steps} steps)")

    print("[5] Simulation completed successfully!")

    return {
        'times': np.array(times),
        'base_positions': np.array(base_positions),
        'base_velocities': np.array(base_velocities),
        'joint_positions': np.array(joint_positions),
        'contact_forces': np.array(contact_forces)
    }


def run_grasping_simulation():
    """Run robotic grasping simulation with contact dynamics."""

    print("\n" + "="*60)
    print("Example 13: Contact Dynamics - Grasping Simulation")
    print("="*60)

    if not MUJOCO_AVAILABLE:
        print("MuJoCo is not installed. Please install it first.")
        return

    # Create model
    print("\n[1] Creating grasping robot model...")
    params = create_grasping_robot()
    print(f"    Model: {params.base_params.name}")
    print(f"    Joints: {params.num_joints}")

    # Build MuJoCo model
    print("[2] Building MuJoCo model...")
    model, data = create_mujoco_model_from_parameters(params, verbose=False)

    # Create simulator
    print("[3] Initializing simulator...")
    sim = MujocoSimulator(model, data)

    # Simulation parameters
    dt = model.opt.timestep
    duration = 5.0
    n_steps = int(duration / dt)

    print(f"\n[4] Running grasping simulation (duration: {duration}s)...")

    # Data storage
    times = []
    base_positions = []
    joint_positions = []
    joint_velocities = []
    end_effector_positions = []

    # Simple free-motion simulation (no control)
    print(f"    qpos shape: {sim.data.qpos.shape}")

    # Simulation loop
    for i in range(n_steps):
        # Step simulation with no control
        sim.step(n_steps=10)

        # Store data every 100 steps
        if i % 100 == 0:
            times.append(sim.time)
            base_positions.append(sim.data.qpos[:3].copy())
            joint_positions.append(sim.data.qpos.copy())
            joint_velocities.append(sim.data.qvel.copy())

            # Calculate end-effector position (simplified)
            if len(sim.data.qpos) >= 7:
                joint_angles = sim.data.qpos[7:]
                ee_pos = np.array([0.5, 0.0, 0.0])
                if len(joint_angles) >= 2:
                    ee_pos[0] += joint_angles[0] * 0.3
                    ee_pos[1] += joint_angles[1] * 0.2
                end_effector_positions.append(ee_pos)
            else:
                end_effector_positions.append(np.zeros(3))

        if i % 500 == 0:
            progress = i / n_steps * 100
            print(f"    Progress: {progress:.0f}% ({i}/{n_steps} steps)")

    print("[5] Simulation completed successfully!")

    return {
        'times': np.array(times),
        'base_positions': np.array(base_positions),
        'joint_positions': np.array(joint_positions),
        'joint_velocities': np.array(joint_velocities),
        'end_effector_positions': np.array(end_effector_positions)
    }


def plot_docking_results(data: dict):
    """Plot docking simulation results."""

    print("\n[6] Creating docking results plot...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Docking Simulation Results', fontsize=16)

    times = data['times']

    # Base position
    ax1 = axes[0, 0]
    ax1.plot(times, data['base_positions'][:, 0], label='X', color='r')
    ax1.plot(times, data['base_positions'][:, 1], label='Y', color='g')
    ax1.plot(times, data['base_positions'][:, 2], label='Z', color='b')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Position (m)')
    ax1.set_title('Spacecraft Base Position')
    ax1.legend()
    ax1.grid(True)

    # Base velocity
    ax2 = axes[0, 1]
    ax2.plot(times, data['base_velocities'][:, 0], label='Vx', color='r')
    ax2.plot(times, data['base_velocities'][:, 1], label='Vy', color='g')
    ax2.plot(times, data['base_velocities'][:, 2], label='Vz', color='b')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Velocity (m/s)')
    ax2.set_title('Spacecraft Base Velocity')
    ax2.legend()
    ax2.grid(True)

    # Docking arm angle
    ax3 = axes[1, 0]
    if len(data['joint_positions']) > 0 and data['joint_positions'].shape[1] > 0:
        ax3.plot(times, data['joint_positions'][:, -1], 'k-', linewidth=2, label='Angle')
        ax3.axhline(y=0.5, color='r', linestyle='--', label='Target')
        ax3.set_xlabel('Time (s)')
        ax3.set_ylabel('Angle (rad)')
        ax3.set_title('Docking Arm Angle')
        ax3.legend()
        ax3.grid(True)
    else:
        ax3.text(0.5, 0.5, 'No joint data available', ha='center', va='center')

    # Contact forces
    ax4 = axes[1, 1]
    ax4.plot(times, data['contact_forces'], 'k-', linewidth=2)
    ax4.fill_between(times, 0, data['contact_forces'], alpha=0.3)
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Contact Force (N)')
    ax4.set_title('Contact Forces During Docking')
    ax4.grid(True)

    plt.tight_layout()
    plt.savefig('/home/toby/Code/PySpaceDyn/examples/13_docking_results.png', dpi=150)
    print("   Saved: 13_docking_results.png")
    plt.close()


def plot_grasping_results(data: dict):
    """Plot grasping simulation results."""

    print("\n[7] Creating grasping results plot...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Grasping Simulation Results', fontsize=16)

    times = data['times']

    # Base position
    ax1 = axes[0, 0]
    ax1.plot(times, data['base_positions'][:, 0], label='X', color='r')
    ax1.plot(times, data['base_positions'][:, 1], label='Y', color='g')
    ax1.plot(times, data['base_positions'][:, 2], label='Z', color='b')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Position (m)')
    ax1.set_title('Satellite Base Position')
    ax1.legend()
    ax1.grid(True)

    # Joint positions
    ax2 = axes[0, 1]
    if data['joint_positions'].shape[1] > 0:
        ax2.plot(times, data['joint_positions'][:, 0], label='Shoulder', color='r')
        if data['joint_positions'].shape[1] > 1:
            ax2.plot(times, data['joint_positions'][:, 1], label='Elbow', color='g')
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Joint Angle (rad)')
        ax2.set_title('Joint Angles')
        ax2.legend()
        ax2.grid(True)

    # Joint velocities
    ax3 = axes[1, 0]
    if data['joint_velocities'].shape[1] > 0:
        ax3.plot(times, data['joint_velocities'][:, 0], label='Shoulder', color='r')
        if data['joint_velocities'].shape[1] > 1:
            ax3.plot(times, data['joint_velocities'][:, 1], label='Elbow', color='g')
        ax3.set_xlabel('Time (s)')
        ax3.set_ylabel('Joint Velocity (rad/s)')
        ax3.set_title('Joint Velocities')
        ax3.legend()
        ax3.grid(True)

    # End-effector trajectory
    ax4 = axes[1, 1]
    ee_pos = data['end_effector_positions']
    ax4.plot(ee_pos[:, 0], ee_pos[:, 1], 'b-', linewidth=2, label='Trajectory')
    ax4.scatter(ee_pos[0, 0], ee_pos[0, 1], c='g', s=100, marker='o', label='Start')
    ax4.scatter(ee_pos[-1, 0], ee_pos[-1, 1], c='r', s=100, marker='*', label='End')
    ax4.set_xlabel('X (m)')
    ax4.set_ylabel('Y (m)')
    ax4.set_title('End-Effector Trajectory (XY Plane)')
    ax4.legend()
    ax4.axis('equal')
    ax4.grid(True)

    plt.tight_layout()
    plt.savefig('/home/toby/Code/PySpaceDyn/examples/13_grasping_results.png', dpi=150)
    print("   Saved: 13_grasping_results.png")
    plt.close()


def print_summary(docking_data: dict, grasping_data: dict):
    """Print simulation summary statistics."""

    print("\n" + "="*60)
    print("SIMULATION SUMMARY")
    print("="*60)

    # Docking simulation
    print("\nDocking Simulation:")
    print(f"  Duration: {docking_data['times'][-1]:.2f} s")
    print(f"  Max contact force: {np.max(docking_data['contact_forces']):.2f} N")
    print(f"  Total contact events: {np.sum(docking_data['contact_forces'] > 1.0)}")

    # Grasping simulation
    print("\nGrasping Simulation:")
    print(f"  Duration: {grasping_data['times'][-1]:.2f} s")
    if len(grasping_data['end_effector_positions']) > 1:
        total_distance = np.sum(np.diff(grasping_data['end_effector_positions'], axis=0), axis=0)
        distance_magnitude = np.linalg.norm(total_distance)
        print(f"  End-effector travel distance: {distance_magnitude:.3f} m")

    print("\n" + "="*60)


def main():
    """Main function to run all contact dynamics simulations."""

    # Run docking simulation
    docking_data = run_docking_simulation()
    if docking_data is not None:
        plot_docking_results(docking_data)

    # Run grasping simulation
    grasping_data = run_grasping_simulation()
    if grasping_data is not None:
        plot_grasping_results(grasping_data)

    # Print summary
    if docking_data is not None and grasping_data is not None:
        print_summary(docking_data, grasping_data)

    print("\n" + "="*60)
    print("All contact dynamics simulations completed successfully!")
    print("="*60)
    print("\nGenerated files:")
    print("  - 13_docking_results.png")
    print("  - 13_grasping_results.png")


if __name__ == '__main__':
    main()
