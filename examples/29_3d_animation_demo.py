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
    """Demo 1: Basic animation with solar deployment (far-end-first strategy)."""
    print("\n" + "="*60)
    print("Demo 1: Basic 3D Animation with Solar Deployment")
    print("="*60)

    # Create a simple satellite with wings
    satellite = create_simple_solar_satellite(
        body_mass=100.0,
        has_left_wing=True,
        has_right_wing=True
    )

    # Build MuJoCo model
    model, data = create_mujoco_model_from_satellite(satellite)

    # Identify wing joint indices
    wing_indices = {'left': [], 'right': []}
    for i in range(model.njnt):
        joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
        if 'left' in joint_name.lower() and 'wing' in joint_name.lower():
            wing_indices['left'].append(i)
        elif 'right' in joint_name.lower() and 'wing' in joint_name.lower():
            wing_indices['right'].append(i)

    # Define initial state callback for restart
    def reset_to_folded_state():
        """Reset solar wings to folded state."""
        # Deployment joints: 0 (stowed against body)
        # Hinge joints: alternating ±π (180°) for accordion stacking
        for i in range(model.njnt):
            joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
            if 'deployment' in joint_name.lower():
                data.qpos[model.jnt_qposadr[i]] = 0.0
            elif 'hinge' in joint_name.lower():
                # Hinge joints: check range to determine direction
                joint_idx = i
                if model.jnt_limited[joint_idx]:
                    jnt_range = model.jnt_range[joint_idx]
                    min_val = jnt_range[0]
                    max_val = jnt_range[1]
                    if max_val > 0:
                        # Positive range [0, π]: fold to +π
                        data.qpos[model.jnt_qposadr[i]] = np.pi
                    else:
                        # Negative range [-π, 0]: fold to -π
                        data.qpos[model.jnt_qposadr[i]] = -np.pi
        mujoco.mj_forward(model, data)

    # Use SolarDeploymentAnimator for far-end-first deployment
    from spacedyn.mujoco import SolarDeploymentAnimator
    import mujoco
    animator = SolarDeploymentAnimator(model, data, wing_indices=wing_indices, fps=30)
    animator.initial_state_callback = reset_to_folded_state
    animator._store_initial_state()

    # Launch viewer
    if not animator.launch_viewer():
        print("Viewer not available. Exiting.")
        return

    print(f"\nAnimating solar deployment with far-end-first strategy (8 panels per wing)...")
    print("  - Far-end hinges (hinge6_7) unfold FIRST and FASTEST")
    print("  - Middle hinges (hinge3_4, hinge4_5, hinge5_6) unfold with MEDIUM delay and speed")
    print("  - Near-end hinges (hinge0_1) unfold LAST and SLOWEST")
    print("  - Deployment joints unfold LAST")
    print("  - Total: 8 panels per wing (16 panels total) for extended solar array")
    print("\nClose the viewer window to stop early.")
    print("\n" + "="*60)
    print("TERMINAL COMMANDS (type in this terminal):")
    print("  'r' or 'restart' - Restart deployment to folded state")
    print("  'q' or 'quit'   - Stop deployment early")
    print("="*60)

    try:
        # Animate deployment with far-end-first strategy (5x longer duration, 50% speed)
        animator.animate_deployment(
            duration=50.0,  # 5x longer (10.0 * 5)
            left_target=np.pi / 2,  # 90° deployment
            right_target=np.pi / 2,  # 90° deployment
            sequential=False,  # Simultaneous deployment
            delay=5.0  # 5x longer (1.0 * 5)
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

    # Define initial state callback for restart
    def reset_to_folded_state():
        """Reset solar wings to folded state."""
        # Deployment joints: 0 (stowed against body)
        # Hinge joints: alternating ±π (180°) for accordion stacking
        for i in range(model.njnt):
            joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
            if 'deployment' in joint_name.lower():
                data.qpos[model.jnt_qposadr[i]] = 0.0
            elif 'hinge' in joint_name.lower():
                # Hinge joints: check range to determine direction
                joint_idx = i
                if model.jnt_limited[joint_idx]:
                    jnt_range = model.jnt_range[joint_idx]
                    min_val = jnt_range[0]
                    max_val = jnt_range[1]
                    if max_val > 0:
                        # Positive range [0, π]: fold to +π
                        data.qpos[model.jnt_qposadr[i]] = np.pi
                    else:
                        # Negative range [-π, 0]: fold to -π
                        data.qpos[model.jnt_qposadr[i]] = -np.pi
        mujoco.mj_forward(model, data)

    # Identify wing joint indices
    wing_indices = {'left': [], 'right': []}
    for i in range(model.njnt):
        joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
        if 'left' in joint_name.lower() and 'wing' in joint_name.lower():
            wing_indices['left'].append(i)
        elif 'right' in joint_name.lower() and 'wing' in joint_name.lower():
            wing_indices['right'].append(i)

    # Create solar deployment animator with restart support
    from spacedyn.mujoco import SolarDeploymentAnimator
    animator = SolarDeploymentAnimator(model, data, wing_indices=wing_indices, fps=30)
    animator.initial_state_callback = reset_to_folded_state
    animator._store_initial_state()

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

    print("\n" + "="*60)
    print("TERMINAL COMMANDS (type in this terminal):")
    print("  'r' or 'restart' - Restart deployment to folded state")
    print("  'q' or 'quit'   - Stop deployment early")
    print("="*60)

    try:
        # Animate deployment (max deployment angle is 90° / π/2) - 5x longer duration, 50% speed
        animator.animate_deployment(
            duration=75.0,  # 5x longer (15.0 * 5)
            left_target=np.pi / 2,  # 90° - within joint range [0, 90°]
            right_target=np.pi / 2,  # 90° - within joint range [0, 90°]
            sequential=sequential,
            delay=10.0  # 5x longer (2.0 * 5)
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
