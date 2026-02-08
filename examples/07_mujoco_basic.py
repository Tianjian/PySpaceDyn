"""
Example 07: MuJoCo Basic Simulation

This example demonstrates basic MuJoCo integration for space robot simulation.
It shows how to:
1. Create a MuJoCo model from ModelParameters
2. Set up a simulation loop
3. Visualize the robot in 3D
4. Read sensor data

Author: PySpaceDyn Team
Date: 2026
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

from spacedyn.models import create_simple_2link_model
from spacedyn.mujoco import create_mujoco_model_from_parameters, MujocoSimulator


def main():
    """Main simulation loop."""
    
    if not MUJOCO_AVAILABLE:
        print("This example requires MuJoCo. Please install it first.")
        return
    
    print("=" * 60)
    print("Example 07: MuJoCo Basic Simulation")
    print("=" * 60)
    
    # Create model parameters
    print("\n[1] Creating model parameters...")
    lp = create_simple_2link_model()
    
    # Create MuJoCo model
    print("[2] Building MuJoCo model...")
    model, data = create_mujoco_model_from_parameters(lp, verbose=True)
    
    # Create simulator
    print("[3] Initializing simulator...")
    sim = MujocoSimulator(model, data)
    
    # Simulation parameters
    dt = model.opt.timestep
    duration = 5.0  # seconds
    n_steps = int(duration / dt)
    
    print(f"\n[4] Starting simulation (duration: {duration}s)...")
    
    # Data storage for plotting
    times = []
    joint_positions = []
    joint_velocities = []
    base_positions = []
    base_quaternions = []
    
    # Control input (zero torque for free motion)
    control_input = np.zeros(lp.num_joints)
    
    # Simulation loop
    print(f"    Simulating {n_steps} steps...")
    for i in range(n_steps):
        # Step simulation
        sim.step(control_input)
        
        # Store data every 10 steps
        if i % 10 == 0:
            state = sim.get_state()
            times.append(sim.time)
            joint_positions.append(state.joint_angles.copy())
            joint_velocities.append(state.joint_velocities.copy())
            base_positions.append(state.base_position.copy())
            base_quaternions.append(state.base_quaternion.copy())
    
    # Convert to numpy arrays
    times = np.array(times)
    joint_positions = np.array(joint_positions)
    joint_velocities = np.array(joint_velocities)
    base_positions = np.array(base_positions)
    base_quaternions = np.array(base_quaternions)
    
    print(f"\n[5] Simulation complete!")
    print(f"    Final time: {sim.time:.3f} s")
    print(f"    Final joint angles: {sim.get_joint_positions()}")
    print(f"    Final base position: {sim.get_base_position()}")
    
    # Visualize results
    print("\n[6] Creating plots...")
    plot_results(times, joint_positions, joint_velocities, 
                 base_positions, base_quaternions)
    
    # Optional: Launch viewer for 3D visualization
    print("\n[7] Would you like to open the 3D viewer?")
    print("    (Close the viewer window when done)")
    
    try:
        with viewer.launch_passive(model, data) as v:
            print("    Viewer launched. Press Ctrl+C to exit.")
            
            # Reset simulation for visualization
            sim.reset()
            
            # Animate simulation
            for i in range(n_steps):
                sim.step(control_input)
                v.sync()
                
    except KeyboardInterrupt:
        print("\nViewer closed.")
    except Exception as e:
        print(f"    Viewer not available: {e}")
        print("    Install mujoco-renderer for visualization: pip install mujoco-renderer")
    
    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


def plot_results(times, joint_positions, joint_velocities,
                 base_positions, base_quaternions):
    """
    Plot simulation results.
    
    Args:
        times: Time array
        joint_positions: Joint angle history
        joint_velocities: Joint velocity history
        base_positions: Base position history
        base_quaternions: Base quaternion history
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('MuJoCo Basic Simulation Results', fontsize=16)
    
    # Joint angles
    if len(joint_positions) > 0 and joint_positions.shape[1] >= 1:
        axes[0, 0].plot(times, joint_positions[:, 0], label='Joint 1')
        if joint_positions.shape[1] >= 2:
            axes[0, 0].plot(times, joint_positions[:, 1], label='Joint 2')
        axes[0, 0].set_xlabel('Time (s)')
        axes[0, 0].set_ylabel('Joint Angle (rad)')
        axes[0, 0].set_title('Joint Positions')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
    else:
        axes[0, 0].text(0.5, 0.5, 'No joints', ha='center', va='center', transform=axes[0, 0].transAxes)
        axes[0, 0].set_title('Joint Positions')
    
    # Joint velocities
    if len(joint_velocities) > 0 and joint_velocities.shape[1] >= 1:
        axes[0, 1].plot(times, joint_velocities[:, 0], label='Joint 1')
        if joint_velocities.shape[1] >= 2:
            axes[0, 1].plot(times, joint_velocities[:, 1], label='Joint 2')
        axes[0, 1].set_xlabel('Time (s)')
        axes[0, 1].set_ylabel('Joint Velocity (rad/s)')
        axes[0, 1].set_title('Joint Velocities')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
    else:
        axes[0, 1].text(0.5, 0.5, 'No joints', ha='center', va='center', transform=axes[0, 1].transAxes)
        axes[0, 1].set_title('Joint Velocities')
    
    # Base position
    axes[0, 2].plot(times, base_positions[:, 0], label='X')
    axes[0, 2].plot(times, base_positions[:, 1], label='Y')
    axes[0, 2].plot(times, base_positions[:, 2], label='Z')
    axes[0, 2].set_xlabel('Time (s)')
    axes[0, 2].set_ylabel('Position (m)')
    axes[0, 2].set_title('Base Position')
    axes[0, 2].legend()
    axes[0, 2].grid(True)
    
    # Quaternion components
    axes[1, 0].plot(times, base_quaternions[:, 0], label='w')
    axes[1, 0].plot(times, base_quaternions[:, 1], label='x')
    axes[1, 0].plot(times, base_quaternions[:, 2], label='y')
    axes[1, 0].plot(times, base_quaternions[:, 3], label='z')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('Quaternion')
    axes[1, 0].set_title('Base Orientation (Quaternion)')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Phase portrait for joint 1
    if len(joint_positions) > 0 and joint_positions.shape[1] >= 1:
        axes[1, 1].plot(joint_positions[:, 0], joint_velocities[:, 0])
        axes[1, 1].set_xlabel('Joint 1 Position (rad)')
        axes[1, 1].set_ylabel('Joint 1 Velocity (rad/s)')
        axes[1, 1].set_title('Phase Portrait - Joint 1')
        axes[1, 1].grid(True)
    else:
        axes[1, 1].text(0.5, 0.5, 'No joints', ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Phase Portrait - Joint 1')
    
    # Phase portrait for joint 2
    if len(joint_positions) > 0 and joint_positions.shape[1] >= 2:
        axes[1, 2].plot(joint_positions[:, 1], joint_velocities[:, 1])
        axes[1, 2].set_xlabel('Joint 2 Position (rad)')
        axes[1, 2].set_ylabel('Joint 2 Velocity (rad/s)')
        axes[1, 2].set_title('Phase Portrait - Joint 2')
        axes[1, 2].grid(True)
    else:
        axes[1, 2].text(0.5, 0.5, 'No joints', ha='center', va='center', transform=axes[1, 2].transAxes)
        axes[1, 2].set_title('Phase Portrait - Joint 2')
    
    plt.tight_layout()
    plt.savefig('/home/toby/Code/PySpaceDyn/examples/example_07_mujoco_basic.png', dpi=150)
    plt.close()
    print("    Plot saved to: examples/example_07_mujoco_basic.png")


if __name__ == "__main__":
    main()
