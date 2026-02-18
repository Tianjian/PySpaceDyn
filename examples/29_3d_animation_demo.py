"""
Example 29: 3D Animation Demo

Demonstrates real-time 3D animation of space robot operations
using MuJoCo viewer.
"""

import numpy as np
from spacedyn.models import (
    SolarWingConfig,
    ManipulatorConfig,
    create_simple_solar_satellite,
    create_space_robot_with_solar_wings
)
from spacedyn.mujoco import (
    create_mujoco_model_from_satellite,
    create_spacecraft_animator,
    MissionAnimator
)


def demo_basic_animation():
    """Demo 1: Basic animation with manual control."""
    print("\n" + "="*60)
    print("Demo 1: Basic 3D Animation")
    print("="*60)
    
    # Create a simple satellite with wings
    satellite = create_simple_solar_satellite(
        body_mass=100.0,
        has_left_wing=True,
        has_right_wing=True
    )
    
    # Build MuJoCo model
    model, data = create_mujoco_model_from_satellite(satellite)
    
    # Create animator
    animator = create_spacecraft_animator(model, data, fps=30, mode="basic")
    
    # Launch viewer
    if not animator.launch_viewer():
        print("Viewer not available. Exiting.")
        return
    
    # Animate for 100 seconds (10x longer)
    duration = 100.0
    
    def control_callback(data, time_progress):
        """Control callback for animation."""
        # Gentle rotation
        return np.sin(time_progress * 2 * np.pi) * 0.1
    
    print(f"\nAnimating for {duration}s...")
    print("Close the viewer window to stop early.")
    
    try:
        animator.animate_sequence(
            duration=duration,
            control_callback=control_callback
        )
    except KeyboardInterrupt:
        print("\nAnimation interrupted by user")
    finally:
        animator.close()


def demo_solar_deployment():
    """Demo 2: Solar array deployment animation."""
    print("\n" + "="*60)
    print("Demo 2: Solar Array Deployment Animation")
    print("="*60)
    
    # Create satellite with solar wings
    satellite = create_simple_solar_satellite(
        body_mass=150.0,
        has_left_wing=True,
        has_right_wing=True
    )
    
    # Build MuJoCo model
    model, data = create_mujoco_model_from_satellite(satellite)
    
    # Create solar deployment animator
    from spacedyn.mujoco import SolarDeploymentAnimator
    animator = SolarDeploymentAnimator(
        model, data,
        wing_indices={'left': [2, 3], 'right': [4, 5]},
        fps=30
    )
    
    # Launch viewer
    if not animator.launch_viewer():
        print("Viewer not available. Exiting.")
        return
    
    print("\nChoose deployment mode:")
    print("  1. Simultaneous deployment")
    print("  2. Sequential deployment (left first)")
    
    try:
        choice = input("\nEnter choice (1-2) [default: 1]: ").strip()
        if choice == "2":
            sequential = True
        else:
            sequential = False
    except (EOFError, KeyboardInterrupt):
        sequential = False
        print("\nUsing simultaneous deployment")
    
    try:
        # Animate deployment
        animator.animate_deployment(
            duration=15.0,
            left_target=np.pi,
            right_target=np.pi,
            sequential=sequential,
            delay=2.0
        )
    except KeyboardInterrupt:
        print("\nAnimation interrupted by user")
    finally:
        animator.close()


def demo_mission_animation():
    """Demo 3: Complete mission animation."""
    print("\n" + "="*60)
    print("Demo 3: Complete Mission Animation")
    print("="*60)
    
    # Create space robot with wings and manipulator
    robot = create_space_robot_with_solar_wings(
        body_mass=120.0,
        arm_dof=5,
        has_solar_wings=True
    )
    
    # Build MuJoCo model
    model, data = create_mujoco_model_from_satellite(robot)
    
    # Create mission animator
    animator = MissionAnimator(model, data, fps=30)
    
    # Define phases
    def phase1_initialization(data, t, i, n):
        """Phase 1: Initialization."""
        pass
    
    def phase2_deployment(data, t, i, n):
        """Phase 2: Solar deployment."""
        progress = (i - (10 * 30)) / (15 * 30)  # Adjust for phase timing
        progress = np.clip(progress, 0, 1)
        angle = progress * np.pi
        
        # Deploy wings (using joint indices)
        if len(data.qpos) > 4:
            data.qpos[2] = angle  # Left wing
            data.qpos[3] = angle  # Right wing
    
    def phase3_operation(data, t, i, n):
        """Phase 3: Manipulator operation."""
        progress = (i - (25 * 30)) / (10 * 30)
        progress = np.clip(progress, 0, 1)
        
        # Move manipulator joints
        if len(data.qpos) > 9:
            data.qpos[4] = 0.5 * np.sin(progress * 2 * np.pi)
            data.qpos[5] = 0.3 * np.cos(progress * 2 * np.pi)
            data.qpos[6] = 0.2 * np.sin(progress * 4 * np.pi)
    
    def phase4_stabilization(data, t, i, n):
        """Phase 4: Stabilization."""
        pass
    
    # Add phases
    animator.add_phase("Initialization", 10.0, phase1_initialization)
    animator.add_phase("Solar Deployment", 15.0, phase2_deployment)
    animator.add_phase("Manipulator Operation", 10.0, phase3_operation)
    animator.add_phase("Stabilization", 5.0, phase4_stabilization)
    
    # Launch viewer
    if not animator.launch_viewer():
        print("Viewer not available. Exiting.")
        return
    
    def control_callback(data, time, phase):
        """Control callback."""
        return np.zeros(data.nu) if data.nu > 0 else None
    
    try:
        # Animate mission
        animator.animate_mission(
            control_callback=control_callback
        )
    except KeyboardInterrupt:
        print("\nAnimation interrupted by user")
    finally:
        animator.close()


def demo_trajectory_animation():
    """Demo 4: Trajectory animation."""
    print("\n" + "="*60)
    print("Demo 4: Manipulator Trajectory Animation")
    print("="*60)
    
    # Create a robot with manipulator only
    robot = create_space_robot_with_solar_wings(
        body_mass=100.0,
        arm_dof=4,
        has_solar_wings=False
    )
    model, data = create_mujoco_model_from_satellite(robot)
    
    # Create manipulator animator
    from spacedyn.mujoco import ManipulatorAnimator
    animator = ManipulatorAnimator(
        model, data,
        joint_indices=[4, 5, 6, 7],  # Manipulator joint indices
        fps=30
    )
    
    # Generate trajectory
    duration = 10.0
    num_points = 100
    trajectory = np.zeros((num_points, 4))
    
    # Figure-8 pattern
    t = np.linspace(0, 2*np.pi, num_points)
    trajectory[:, 0] = 0.3 * np.sin(t)  # Joint 1
    trajectory[:, 1] = 0.3 * np.cos(t)  # Joint 2
    trajectory[:, 2] = 0.2 * np.sin(2*t)  # Joint 3
    trajectory[:, 3] = 0.1 * np.cos(2*t)  # Joint 4
    
    # Launch viewer
    if not animator.launch_viewer():
        print("Viewer not available. Exiting.")
        return
    
    try:
        # Animate trajectory
        animator.animate_trajectory(
            trajectory=trajectory,
            duration=duration
        )
    except KeyboardInterrupt:
        print("\nAnimation interrupted by user")
    finally:
        animator.close()


def main():
    """Run 3D animation demos."""
    print("\n" + "="*60)
    print("PySpaceDyn 3D Animation Demo")
    print("="*60)
    print("\nThis demo requires MuJoCo viewer to be installed.")
    print("Install with: pip install mujoco-python-viewer")
    print()
    
    demos = [
        ("Basic Animation", demo_basic_animation),
        ("Solar Deployment", demo_solar_deployment),
        ("Mission Animation", demo_mission_animation),
        ("Trajectory Animation", demo_trajectory_animation)
    ]
    
    print("Available demos:")
    for i, (name, _) in enumerate(demos, 1):
        print(f"  {i}. {name}")
    print(f"  0. Run all demos")
    
    try:
        choice = input("\nSelect demo (0-4) [default: 0]: ").strip()
        
        if not choice:
            choice = "0"
        
        if choice == "0":
            # Run all demos
            for name, demo_func in demos:
                demo_func()
        elif choice.isdigit() and 1 <= int(choice) <= len(demos):
            demos[int(choice) - 1][1]()
        else:
            print("Invalid choice. Running all demos.")
            for name, demo_func in demos:
                demo_func()
    
    except KeyboardInterrupt:
        print("\nDemo interrupted by user")
    except EOFError:
        print("\nRunning all demos...")
        for name, demo_func in demos:
            demo_func()
    finally:
        print("\nDemo complete!")


if __name__ == '__main__':
    main()
