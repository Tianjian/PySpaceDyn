"""
Example 35: 3D Animation Demo (Copied from Demo 29)

Demonstrates real-time 3D animation of space robot operations
using MuJoCo viewer.

Usage:
    python examples/35_3d_animation_demo.py [demo_number]
    
Arguments:
    demo_number: 0-4 (optional), select specific demo to run
                0 = Run all demos (default)
                1 = Basic Animation
                2 = Solar Deployment
                3 = Mission Animation
                4 = Trajectory Animation
"""

import numpy as np
import sys
import argparse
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
    import mujoco

    print("\n" + "="*60)
    print("Demo 3: Complete Mission Animation")
    print("="*60)

    # Create space robot with wings and manipulator
    robot = create_space_robot_with_solar_wings(
        body_mass=120.0,
        arm_dof=4,  # Simplified to 4 DOF
        has_solar_wings=True
    )

    # Build MuJoCo model with AstroMesh
    model, data = create_mujoco_model_from_satellite(
        robot,
        include_astromesh=True,    # Enable AstroMesh
        astromesh_offset=2.0,      # Z-axis offset: 2m
        verbose=True
    )

    # Find joint indices dynamically
    wing_indices = {'left': [], 'right': []}
    arm_joint_indices = []

    # Find the arm link body to adjust base position
    arm_link_0_body_idx = -1
    for i in range(model.nbody):
        body_name = model.names[model.name_bodyadr[i]:].split(b'\x00')[0].decode('utf-8')
        if body_name == 'arm_link_0':
            arm_link_0_body_idx = i
            print(f"  Found arm_link_0 body: idx={i}")
            break

    print("\nAnalyzing model joints...")
    for i in range(model.njnt):
        joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
        if 'left' in joint_name.lower() and 'wing' in joint_name.lower():
            wing_indices['left'].append(i)
            print(f"  Left wing joint: {joint_name} (idx={i})")
        elif 'right' in joint_name.lower() and 'wing' in joint_name.lower():
            wing_indices['right'].append(i)
            print(f"  Right wing joint: {joint_name} (idx={i})")
        elif 'arm' in joint_name.lower() or 'manipulator' in joint_name.lower():
            arm_joint_indices.append(i)
            print(f"  Arm joint: {joint_name} (idx={i})")

    print(f"\nFound {len(arm_joint_indices)} arm joints")

    # Store arm joint qpos indices for easy access
    arm_qpos_indices = [model.jnt_qposadr[j] for j in arm_joint_indices]

    # Get AstroMesh joint indices
    astromesh_hinge1_joints = []
    astromesh_hinge2_joints = []
    astromesh_hinge3_joints = []

    print("\nAnalyzing AstroMesh joints...")
    for i in range(6):  # 6 ribs
        hinge1_name = f"rib_{i}_hinge1"
        hinge2_name = f"rib_{i}_hinge2"
        hinge3_name = f"rib_{i}_hinge3"

        hinge1_idx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, hinge1_name)
        hinge2_idx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, hinge2_name)
        hinge3_idx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, hinge3_name)

        if hinge1_idx >= 0:
            astromesh_hinge1_joints.append(hinge1_idx)
            print(f"  {hinge1_name}: idx={hinge1_idx}")
        if hinge2_idx >= 0:
            astromesh_hinge2_joints.append(hinge2_idx)
            print(f"  {hinge2_name}: idx={hinge2_idx}")
        if hinge3_idx >= 0:
            astromesh_hinge3_joints.append(hinge3_idx)
            print(f"  {hinge3_name}: idx={hinge3_idx}")

    print(f"\nFound {len(astromesh_hinge1_joints)} AstroMesh hinge1 joints")
    print(f"Found {len(astromesh_hinge2_joints)} AstroMesh hinge2 joints")
    print(f"Found {len(astromesh_hinge3_joints)} AstroMesh hinge3 joints")

    # Get reflector geom index for transparency control
    reflector_geom_idx = -1
    for i in range(model.ngeom):
        geom_name = model.names[model.name_geomadr[i]:].split(b'\x00')[0].decode('utf-8')
        if geom_name == 'reflector_geom':
            reflector_geom_idx = i
            print(f"\nFound reflector geom: idx={i}")
            break

    # Get AstroMesh hub freejoint qposadr for movement
    astromesh_hub_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'astromesh_hub')
    astromesh_freejoint_idx = -1
    astromesh_qposadr = -1
    if astromesh_hub_body_id >= 0:
        astromesh_freejoint_idx = model.body_jntadr[astromesh_hub_body_id]
        if astromesh_freejoint_idx >= 0:
            astromesh_qposadr = model.jnt_qposadr[astromesh_freejoint_idx]
            print(f"\nAstroMesh hub freejoint: idx={astromesh_freejoint_idx}, qposadr={astromesh_qposadr}")
        else:
            print("\nWarning: AstroMesh hub has no freejoint")
    else:
        print("\nWarning: AstroMesh hub body not found")

    # Create mission animator
    animator = MissionAnimator(model, data, fps=30)

    # Store initial floating base state
    initial_base_pos = data.qpos[0:3].copy()
    initial_base_quat = data.qpos[3:7].copy()

    # Define phases
    def phase1_initialization(data, t, i, n):
        """Phase 1: Initialization - prepare for deployment."""
        # Reset velocities to prevent instability
        data.qvel[:] = 0.0

        # Keep base fixed at origin
        data.qpos[0:3] = initial_base_pos
        data.qpos[3:7] = initial_base_quat

        # Lock AstroMesh freejoint with high damping before Phase 5.5
        if astromesh_freejoint_idx >= 0:
            for dof_idx in range(model.jnt_dofadr[astromesh_freejoint_idx],
                             model.jnt_dofadr[astromesh_freejoint_idx] + 6):
                model.dof_damping[dof_idx] = 5000.0  # Very high damping

        # Set arm base position to initial: (-0.05, 0.10, +0.20)
        # Note: We need to modify the model's body position
        if arm_link_0_body_idx >= 0:
            # Set to initial position: (-0.05, 0.10, +0.20)
            model.body_pos[arm_link_0_body_idx, 0] = -0.05  # X: -0.05
            model.body_pos[arm_link_0_body_idx, 1] = 0.10   # Y: 0.10 (initial)
            model.body_pos[arm_link_0_body_idx, 2] = 0.20   # Z: +0.20 (initial, note positive)

        # Ensure wings are in folded state
        for side in ['left', 'right']:
            for j in wing_indices[side]:
                qpos_idx = model.jnt_qposadr[j]
                joint_name = model.names[model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')
                if 'deployment' in joint_name.lower():
                    data.qpos[qpos_idx] = 0.0
                elif 'hinge' in joint_name.lower():
                    joint_idx = j
                    if model.jnt_limited[joint_idx]:
                        jnt_range = model.jnt_range[joint_idx]
                        max_val = jnt_range[1]
                        if max_val > 0:
                            data.qpos[qpos_idx] = np.pi
                        else:
                            data.qpos[qpos_idx] = -np.pi

        # Ensure arm is in folded state (all joints at π = 180°)
        # With Y-axis rotation joints, this folds the arm segments in -Z direction,
        # parallel to the 40cm Z-edge, hugging the 40cm×10cm face
        for qpos_idx in arm_qpos_indices:
            data.qpos[qpos_idx] = np.pi  # 180° - fully folded

        # Lock arm joints in folded state by setting very high damping
        for j in arm_joint_indices:
            dof_idx = model.jnt_dofadr[j]
            model.dof_damping[dof_idx] = 5000.0  # Very high damping to lock joints

        # Ensure AstroMesh is in stowed state (all hinge joints at max angle)
        # For umbrella ribs with range (0.0, 1.5), max angle = 1.5 rad (stowed/folded)
        for i in range(6):
            if i < len(astromesh_hinge1_joints) and astromesh_hinge1_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge1_joints[i]]
                j1_min, j1_max = model.jnt_range[astromesh_hinge1_joints[i]]
                data.qpos[qpos_idx] = j1_max  # Stowed state

            if i < len(astromesh_hinge2_joints) and astromesh_hinge2_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge2_joints[i]]
                j2_min, j2_max = model.jnt_range[astromesh_hinge2_joints[i]]
                data.qpos[qpos_idx] = j2_max  # Stowed state

            if i < len(astromesh_hinge3_joints) and astromesh_hinge3_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge3_joints[i]]
                j3_min, j3_max = model.jnt_range[astromesh_hinge3_joints[i]]
                data.qpos[qpos_idx] = j3_max  # Stowed state

        # Lock AstroMesh freejoint at initial position (Z=-0.2m) before Phase 5.5
        if astromesh_qposadr >= 0:
            data.qpos[astromesh_qposadr:astromesh_qposadr+3] = [0, 0, -0.2]
            data.qpos[astromesh_qposadr+3:astromesh_qposadr+7] = [1, 0, 0, 0]  # Quaternion (no rotation)

        mujoco.mj_forward(model, data)

    def phase2_solar_deployment(data, t, i, n):
        """Phase 2: Solar deployment - unfold solar wings (far-end-first strategy)."""
        # Reset velocities to prevent instability at phase transitions
        data.qvel[:] = 0.0

        # Keep base fixed at origin
        data.qpos[0:3] = initial_base_pos
        data.qpos[3:7] = initial_base_quat

        # Phase 2: 10 to 60 seconds (50s duration)
        phase_start = 10.0
        phase_duration = 50.0
        phase_progress = np.clip((t - phase_start) / phase_duration, 0, 1)

        # Lock solar wing joints at the end of deployment to prevent movement
        if phase_progress >= 1.0:
            # Set very high damping to lock all solar wing joints
            for side in ['left', 'right']:
                for j in wing_indices[side]:
                    dof_idx = model.jnt_dofadr[j]
                    model.dof_damping[dof_idx] = 5000.0  # Very high damping to lock joints

        # Use far-end-first deployment strategy
        for side in ['left', 'right']:
            for j in wing_indices[side]:
                qpos_idx = model.jnt_qposadr[j]
                joint_name = model.names[model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')

                if 'deployment' in joint_name.lower():
                    # Deployment joint: 0° → π/2 (90°)
                    deploy_progress = phase_progress * phase_progress * (3 - 2 * phase_progress)
                    deploy_progress = min(1.0, deploy_progress * 2.0)
                    data.qpos[qpos_idx] = deploy_progress * (np.pi / 2)

                elif 'hinge' in joint_name.lower():
                    hinge_idx = -1
                    # Extract hinge index from name
                    for idx in range(10):
                        if f'hinge{idx}_' in joint_name:
                            hinge_idx = idx
                            break

                    if hinge_idx >= 0:
                        # Far-end-first deployment with linear gradients (8 panels = 7 hinges)
                        start_delays = [0.54, 0.45, 0.36, 0.27, 0.18, 0.09, 0.0]
                        speed_factors = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]

                        if hinge_idx < len(start_delays):
                            start_delay = start_delays[hinge_idx]
                            speed_factor = speed_factors[hinge_idx]

                            if phase_progress > start_delay:
                                effective_progress = (phase_progress - start_delay) / (1.0 - start_delay)
                                hinge_progress = min(1.0, effective_progress * speed_factor)
                            else:
                                hinge_progress = 0.0

                            joint_idx = j
                            if model.jnt_limited[joint_idx]:
                                jnt_range = model.jnt_range[joint_idx]
                                max_val = jnt_range[1]
                                if max_val > 0:
                                    data.qpos[qpos_idx] = (1 - hinge_progress * hinge_progress * (3 - 2 * hinge_progress)) * np.pi
                                else:
                                    data.qpos[qpos_idx] = (1 - hinge_progress * hinge_progress * (3 - 2 * hinge_progress)) * (-np.pi)

        # Keep arm in folded state during solar deployment
        for qpos_idx in arm_qpos_indices:
            data.qpos[qpos_idx] = np.pi

        # Keep arm base at initial position: (-0.05, 0.10, +0.20)
        if arm_link_0_body_idx >= 0:
            model.body_pos[arm_link_0_body_idx, 0] = -0.05
            model.body_pos[arm_link_0_body_idx, 1] = 0.10
            model.body_pos[arm_link_0_body_idx, 2] = 0.20

        # Keep AstroMesh in stowed state during solar deployment
        for i in range(6):
            if i < len(astromesh_hinge1_joints) and astromesh_hinge1_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge1_joints[i]]
                j1_min, j1_max = model.jnt_range[astromesh_hinge1_joints[i]]
                data.qpos[qpos_idx] = j1_max  # Stowed state

            if i < len(astromesh_hinge2_joints) and astromesh_hinge2_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge2_joints[i]]
                j2_min, j2_max = model.jnt_range[astromesh_hinge2_joints[i]]
                data.qpos[qpos_idx] = j2_max  # Stowed state

            if i < len(astromesh_hinge3_joints) and astromesh_hinge3_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge3_joints[i]]
                j3_min, j3_max = model.jnt_range[astromesh_hinge3_joints[i]]
                data.qpos[qpos_idx] = j3_max  # Stowed state

        # Lock AstroMesh freejoint at initial position (Z=-0.2m) before Phase 5.5
        if astromesh_qposadr >= 0:
            data.qpos[astromesh_qposadr:astromesh_qposadr+3] = [0, 0, -0.2]
            data.qpos[astromesh_qposadr+3:astromesh_qposadr+7] = [1, 0, 0, 0]  # Quaternion (no rotation)

        mujoco.mj_forward(model, data)

    def phase3_base_translation(data, t, i, n):
        """Phase 2: Arm base translation - move from (-0.05, 0.10, +0.20) to (-0.05, 0.15, +0.20)."""
        # Reset velocities to prevent instability at phase transitions
        data.qvel[:] = 0.0

        # Keep base fixed at origin
        data.qpos[0:3] = initial_base_pos
        data.qpos[3:7] = initial_base_quat

        # Phase 3: 60 to 65 seconds (after solar deployment at 10-60s)
        phase_start = 60.0
        phase_duration = 5.0
        phase_progress = np.clip((t - phase_start) / phase_duration, 0, 1)

        # Smooth transition using smoothstep
        smooth_progress = phase_progress * phase_progress * (3 - 2 * phase_progress)

        # Interpolate Y position: 0.10 → 0.15
        y_start = 0.10
        y_end = 0.15
        y_current = y_start + smooth_progress * (y_end - y_start)

        # Update arm base position
        if arm_link_0_body_idx >= 0:
            model.body_pos[arm_link_0_body_idx, 0] = -0.05          # X: constant -0.05
            model.body_pos[arm_link_0_body_idx, 1] = y_current       # Y: 0.10 → 0.15
            model.body_pos[arm_link_0_body_idx, 2] = 0.20           # Z: constant +0.20

        # Keep arm in folded state during base translation
        for qpos_idx in arm_qpos_indices:
            data.qpos[qpos_idx] = np.pi  # 180° - fully folded

        # Keep solar wings locked in deployed state
        for side in ['left', 'right']:
            for j in wing_indices[side]:
                dof_idx = model.jnt_dofadr[j]
                model.dof_damping[dof_idx] = 5000.0  # Very high damping to lock joints

        # Keep AstroMesh in stowed state during arm deployment
        for i in range(6):
            if i < len(astromesh_hinge1_joints) and astromesh_hinge1_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge1_joints[i]]
                j1_min, j1_max = model.jnt_range[astromesh_hinge1_joints[i]]
                data.qpos[qpos_idx] = j1_max  # Stowed state

            if i < len(astromesh_hinge2_joints) and astromesh_hinge2_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge2_joints[i]]
                j2_min, j2_max = model.jnt_range[astromesh_hinge2_joints[i]]
                data.qpos[qpos_idx] = j2_max  # Stowed state

            if i < len(astromesh_hinge3_joints) and astromesh_hinge3_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge3_joints[i]]
                j3_min, j3_max = model.jnt_range[astromesh_hinge3_joints[i]]
                data.qpos[qpos_idx] = j3_max  # Stowed state

        # Lock AstroMesh freejoint at initial position (Z=-0.2m) before Phase 5.5
        if astromesh_qposadr >= 0:
            data.qpos[astromesh_qposadr:astromesh_qposadr+3] = [0, 0, -0.2]
            data.qpos[astromesh_qposadr+3:astromesh_qposadr+7] = [1, 0, 0, 0]  # Quaternion (no rotation)

        mujoco.mj_forward(model, data)

    def phase3_first_joint(data, t, i, n):
        """Phase 3: First joint deployment - rotate first joint 180°, then lock it."""
        # Unlock arm joints for deployment
        for j in arm_joint_indices:
            dof_idx = model.jnt_dofadr[j]
            model.dof_damping[dof_idx] = 1.0  # Normal damping for operation

        # Reset velocities to prevent instability at phase transitions
        data.qvel[:] = 0.0

        # Keep base fixed at origin
        data.qpos[0:3] = initial_base_pos
        data.qpos[3:7] = initial_base_quat

        # Phase 4: 65 to 70 seconds (after base translation at 60-65s)
        phase_start = 65.0
        phase_duration = 5.0
        phase_progress = np.clip((t - phase_start) / phase_duration, 0, 1)

        # Keep base at final position: (-0.05, 0.15, +0.20)
        if arm_link_0_body_idx >= 0:
            model.body_pos[arm_link_0_body_idx, 0] = -0.05  # X: -0.05
            model.body_pos[arm_link_0_body_idx, 1] = 0.15   # Y: 0.15 (final)
            model.body_pos[arm_link_0_body_idx, 2] = 0.20   # Z: +0.20

        # Only rotate the first joint (arm_joint_0) from π to 0 (180° to 0°)
        # This is a 180° (π rad) rotation in the opposite direction
        if len(arm_qpos_indices) > 0:
            first_joint_qpos_idx = arm_qpos_indices[0]
            first_joint_model_idx = arm_joint_indices[0]

            # Smooth rotation from π to 0 (reverse direction: wraps around through 2π)
            smooth_progress = phase_progress * phase_progress * (3 - 2 * phase_progress)
            data.qpos[first_joint_qpos_idx] = np.pi + smooth_progress * np.pi  # π → 2π (equivalent to π → 0 but in opposite direction)

        # Keep other joints in folded state
        for qpos_idx in arm_qpos_indices[1:]:
            data.qpos[qpos_idx] = np.pi  # 180° - fully folded

        # Keep solar wings locked in deployed state
        for side in ['left', 'right']:
            for j in wing_indices[side]:
                dof_idx = model.jnt_dofadr[j]
                model.dof_damping[dof_idx] = 5000.0  # Very high damping to lock joints

        # Lock the first joint at the end of this phase
        if phase_progress >= 1.0:
            if len(arm_joint_indices) > 0:
                dof_idx = model.jnt_dofadr[arm_joint_indices[0]]
                model.dof_damping[dof_idx] = 5000.0  # Lock first joint

        # Keep AstroMesh in stowed state during first joint deployment
        for i in range(6):
            if i < len(astromesh_hinge1_joints) and astromesh_hinge1_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge1_joints[i]]
                j1_min, j1_max = model.jnt_range[astromesh_hinge1_joints[i]]
                data.qpos[qpos_idx] = j1_max  # Stowed state

            if i < len(astromesh_hinge2_joints) and astromesh_hinge2_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge2_joints[i]]
                j2_min, j2_max = model.jnt_range[astromesh_hinge2_joints[i]]
                data.qpos[qpos_idx] = j2_max  # Stowed state

            if i < len(astromesh_hinge3_joints) and astromesh_hinge3_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge3_joints[i]]
                j3_min, j3_max = model.jnt_range[astromesh_hinge3_joints[i]]
                data.qpos[qpos_idx] = j3_max  # Stowed state

        # Lock AstroMesh freejoint at initial position (Z=-0.2m) before Phase 5.5
        if astromesh_qposadr >= 0:
            data.qpos[astromesh_qposadr:astromesh_qposadr+3] = [0, 0, -0.2]
            data.qpos[astromesh_qposadr+3:astromesh_qposadr+7] = [1, 0, 0, 0]  # Quaternion (no rotation)

        mujoco.mj_forward(model, data)

    def phase4_arm_deployment(data, t, i, n):
        """Phase 4: Other joints deployment - sequentially deploy remaining joints."""
        # Unlock remaining joints (first joint remains locked)
        for j_idx, j in enumerate(arm_joint_indices):
            dof_idx = model.jnt_dofadr[j]
            if j_idx == 0:
                # Keep first joint locked
                model.dof_damping[dof_idx] = 5000.0
            else:
                # Unlock other joints
                model.dof_damping[dof_idx] = 1.0

        # Reset velocities to prevent instability at phase transitions
        data.qvel[:] = 0.0

        # Keep base fixed at origin
        data.qpos[0:3] = initial_base_pos
        data.qpos[3:7] = initial_base_quat

        # Phase 5: 70 to 85 seconds (15 seconds duration)
        phase_start = 70.0
        phase_duration = 15.0
        phase_progress = np.clip((t - phase_start) / phase_duration, 0, 1)

        # Keep base at final position: (-0.05, 0.15, +0.20)
        if arm_link_0_body_idx >= 0:
            model.body_pos[arm_link_0_body_idx, 0] = -0.05
            model.body_pos[arm_link_0_body_idx, 1] = 0.15
            model.body_pos[arm_link_0_body_idx, 2] = 0.20

        # Keep first joint locked at its final position from Phase 3 (2π ≡ 0)
        if len(arm_qpos_indices) > 0:
            data.qpos[arm_qpos_indices[0]] = 0  # 0° - locked position

        # Sequentially deploy other joints from π to 0 (folded to extended)
        # Each joint starts after a delay for cascading effect
        num_remaining_joints = len(arm_qpos_indices[1:])
        if num_remaining_joints > 0:
            for j_idx, qpos_idx in enumerate(arm_qpos_indices[1:]):
                # Calculate start delay for this joint (cascade effect)
                delay = j_idx * 0.15  # 0.15s delay between joints
                local_progress = np.clip((phase_progress * phase_duration - delay) / (phase_duration - delay), 0, 1)
                smooth_progress = local_progress * local_progress * (3 - 2 * local_progress)

                # Rotate from π to 0 (180° to 0°)
                data.qpos[qpos_idx] = np.pi - smooth_progress * np.pi

        # Keep solar wings locked in deployed state
        for side in ['left', 'right']:
            for j in wing_indices[side]:
                dof_idx = model.jnt_dofadr[j]
                model.dof_damping[dof_idx] = 5000.0  # Very high damping to lock joints

        # Keep AstroMesh in stowed state during arm deployment
        for i in range(6):
            if i < len(astromesh_hinge1_joints) and astromesh_hinge1_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge1_joints[i]]
                j1_min, j1_max = model.jnt_range[astromesh_hinge1_joints[i]]
                data.qpos[qpos_idx] = j1_max  # Stowed state

            if i < len(astromesh_hinge2_joints) and astromesh_hinge2_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge2_joints[i]]
                j2_min, j2_max = model.jnt_range[astromesh_hinge2_joints[i]]
                data.qpos[qpos_idx] = j2_max  # Stowed state

            if i < len(astromesh_hinge3_joints) and astromesh_hinge3_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge3_joints[i]]
                j3_min, j3_max = model.jnt_range[astromesh_hinge3_joints[i]]
                data.qpos[qpos_idx] = j3_max  # Stowed state

        # Lock AstroMesh freejoint at initial position (Z=-0.2m) before Phase 5.5
        if astromesh_qposadr >= 0:
            data.qpos[astromesh_qposadr:astromesh_qposadr+3] = [0, 0, -0.2]
            data.qpos[astromesh_qposadr+3:astromesh_qposadr+7] = [1, 0, 0, 0]  # Quaternion (no rotation)

        mujoco.mj_forward(model, data)

    def phase5_stabilization(data, t, i, n):
        """Phase 5: Stabilization - final configuration."""
        # Reset velocities to prevent instability at phase transitions
        data.qvel[:] = 0.0

        # Keep base fixed at origin
        data.qpos[0:3] = initial_base_pos
        data.qpos[3:7] = initial_base_quat

        # Keep base at final position: (-0.05, 0.15, +0.20)
        if arm_link_0_body_idx >= 0:
            model.body_pos[arm_link_0_body_idx, 0] = -0.05
            model.body_pos[arm_link_0_body_idx, 1] = 0.15
            model.body_pos[arm_link_0_body_idx, 2] = 0.20

        # All joints at extended position (0)
        for qpos_idx in arm_qpos_indices:
            data.qpos[qpos_idx] = 0  # 0° - extended

        # Keep solar wings locked in deployed state
        for side in ['left', 'right']:
            for j in wing_indices[side]:
                dof_idx = model.jnt_dofadr[j]
                model.dof_damping[dof_idx] = 5000.0  # Very high damping to lock joints

        # Keep AstroMesh in stowed state at -0.2m during arm deployment
        for i in range(6):
            if i < len(astromesh_hinge1_joints) and astromesh_hinge1_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge1_joints[i]]
                j1_min, j1_max = model.jnt_range[astromesh_hinge1_joints[i]]
                data.qpos[qpos_idx] = j1_max  # Stowed state

            if i < len(astromesh_hinge2_joints) and astromesh_hinge2_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge2_joints[i]]
                j2_min, j2_max = model.jnt_range[astromesh_hinge2_joints[i]]
                data.qpos[qpos_idx] = j2_max  # Stowed state

            if i < len(astromesh_hinge3_joints) and astromesh_hinge3_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge3_joints[i]]
                j3_min, j3_max = model.jnt_range[astromesh_hinge3_joints[i]]
                data.qpos[qpos_idx] = j3_max  # Stowed state

        # Keep AstroMesh at -0.2m (initial position)
        if astromesh_qposadr >= 0:
            data.qpos[astromesh_qposadr:astromesh_qposadr+3] = [0, 0, -0.2]
            data.qpos[astromesh_qposadr+3:astromesh_qposadr+7] = [1, 0, 0, 0]  # Quaternion (no rotation)

        mujoco.mj_forward(model, data)

    def phase5_5_astromesh_movement(data, t, i, n):
        """Phase 5.5: AstroMesh Movement - move from Z=-0.2m to Z=1.5988m, then translate to [-0.4780, 0.8914, 1.5988]."""
        # Unlock AstroMesh freejoint for movement
        if astromesh_freejoint_idx >= 0:
            for dof_idx in range(model.jnt_dofadr[astromesh_freejoint_idx],
                             model.jnt_dofadr[astromesh_freejoint_idx] + 6):
                model.dof_damping[dof_idx] = 1.0  # Normal damping for movement

        # Reset velocities to prevent instability at phase transitions
        data.qvel[:] = 0.0
        data.qpos[0:3] = initial_base_pos
        data.qpos[3:7] = initial_base_quat

        # Phase 5.5: 85 to 90 seconds (5 seconds duration)
        phase_start = 85.0
        phase_duration = 5.0
        phase_progress = np.clip((t - phase_start) / phase_duration, 0, 1)

        # Split into two sub-phases
        # Sub-phase 1 (0-50%): Z movement from -0.2m to 1.5988m
        # Sub-phase 2 (50-100%): XY translation to [-0.4780, 0.8914, 1.5988]

        if phase_progress <= 0.5:
            # Sub-phase 1: Z-axis movement
            z_progress = phase_progress / 0.5  # Normalize to [0, 1]
            smooth_progress = z_progress * z_progress * (3 - 2 * z_progress)

            # Interpolate Z position: -0.2m → 1.5988m
            z_start = -0.2
            z_end = 1.5988
            z_current = z_start + smooth_progress * (z_end - z_start)

            # X and Y stay at origin
            x_current = 0.0
            y_current = 0.0
        else:
            # Sub-phase 2: XY translation (Z stays at 1.5988m)
            xy_progress = (phase_progress - 0.5) / 0.5  # Normalize to [0, 1]
            smooth_progress = xy_progress * xy_progress * (3 - 2 * xy_progress)

            # Start position: [0, 0, 1.5988]
            # End position: [-0.4780, 0.8914, 1.5988]
            x_start = 0.0
            x_end = -0.4780
            y_start = 0.0
            y_end = 0.8914

            x_current = x_start + smooth_progress * (x_end - x_start)
            y_current = y_start + smooth_progress * (y_end - y_start)
            z_current = 1.5988  # Z stays constant

        # Update AstroMesh position
        if astromesh_qposadr >= 0:
            data.qpos[astromesh_qposadr:astromesh_qposadr+3] = [x_current, y_current, z_current]

        # Keep solar wings locked in deployed state
        for side in ['left', 'right']:
            for j in wing_indices[side]:
                dof_idx = model.jnt_dofadr[j]
                model.dof_damping[dof_idx] = 5000.0

        # Keep arm in deployed state
        for qpos_idx in arm_qpos_indices:
            data.qpos[qpos_idx] = 0.0

        # Keep AstroMesh ribs in stowed state during movement
        for i in range(6):
            if i < len(astromesh_hinge1_joints) and astromesh_hinge1_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge1_joints[i]]
                j1_min, j1_max = model.jnt_range[astromesh_hinge1_joints[i]]
                data.qpos[qpos_idx] = j1_max  # Stowed state

            if i < len(astromesh_hinge2_joints) and astromesh_hinge2_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge2_joints[i]]
                j2_min, j2_max = model.jnt_range[astromesh_hinge2_joints[i]]
                data.qpos[qpos_idx] = j2_max  # Stowed state

            if i < len(astromesh_hinge3_joints) and astromesh_hinge3_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge3_joints[i]]
                j3_min, j3_max = model.jnt_range[astromesh_hinge3_joints[i]]
                data.qpos[qpos_idx] = j3_max  # Stowed state

        # Keep base at final position: (-0.05, 0.15, +0.20)
        if arm_link_0_body_idx >= 0:
            model.body_pos[arm_link_0_body_idx, 0] = -0.05
            model.body_pos[arm_link_0_body_idx, 1] = 0.15
            model.body_pos[arm_link_0_body_idx, 2] = 0.20

        mujoco.mj_forward(model, data)

    def phase6_astromesh_deployment(data, t, i, n):
        """Phase 6: AstroMesh deployment - unfold umbrella ribs at [-0.4780, 0.8914, 1.5988]."""
        # Lock AstroMesh freejoint at final position during deployment
        if astromesh_freejoint_idx >= 0:
            for dof_idx in range(model.jnt_dofadr[astromesh_freejoint_idx],
                             model.jnt_dofadr[astromesh_freejoint_idx] + 6):
                model.dof_damping[dof_idx] = 5000.0  # Very high damping to lock position

        # Reset velocities to prevent instability
        data.qvel[:] = 0.0
        data.qpos[0:3] = initial_base_pos
        data.qpos[3:7] = initial_base_quat

        # Phase 6: 90 to 110 seconds (20 seconds duration)
        phase_start = 90.0
        phase_duration = 20.0
        phase_progress = np.clip((t - phase_start) / phase_duration, 0, 1)

        # Ensure AstroMesh is at final position [-0.4780, 0.8914, 1.5988] during deployment
        if astromesh_qposadr >= 0:
            data.qpos[astromesh_qposadr:astromesh_qposadr+3] = [-0.4780, 0.8914, 1.5988]

        # Keep solar wings locked in deployed state
        for side in ['left', 'right']:
            for j in wing_indices[side]:
                dof_idx = model.jnt_dofadr[j]
                model.dof_damping[dof_idx] = 5000.0

        # Keep arm in deployed state
        for qpos_idx in arm_qpos_indices:
            data.qpos[qpos_idx] = 0.0

        # AstroMesh deployment: interpolate from max (stowed) to min (deployed)
        for i in range(6):
            if i < len(astromesh_hinge1_joints) and astromesh_hinge1_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge1_joints[i]]
                j1_min, j1_max = model.jnt_range[astromesh_hinge1_joints[i]]
                data.qpos[qpos_idx] = j1_max - phase_progress * (j1_max - j1_min)

            if i < len(astromesh_hinge2_joints) and astromesh_hinge2_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge2_joints[i]]
                j2_min, j2_max = model.jnt_range[astromesh_hinge2_joints[i]]
                data.qpos[qpos_idx] = j2_max - phase_progress * (j2_max - j2_min)

            if i < len(astromesh_hinge3_joints) and astromesh_hinge3_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge3_joints[i]]
                j3_min, j3_max = model.jnt_range[astromesh_hinge3_joints[i]]
                data.qpos[qpos_idx] = j3_max - phase_progress * (j3_max - j3_min)

        # Keep base at final position: (-0.05, 0.15, +0.20)
        if arm_link_0_body_idx >= 0:
            model.body_pos[arm_link_0_body_idx, 0] = -0.05
            model.body_pos[arm_link_0_body_idx, 1] = 0.15
            model.body_pos[arm_link_0_body_idx, 2] = 0.20

        mujoco.mj_forward(model, data)

    def phase7_final_stabilization(data, t, i, n):
        """Phase 7: Final stabilization - all systems in deployed state."""
        # Reset velocities to prevent instability
        data.qvel[:] = 0.0
        data.qpos[0:3] = initial_base_pos
        data.qpos[3:7] = initial_base_quat

        # Show reflector mesh by setting semi-transparency (alpha=0.3)
        if reflector_geom_idx >= 0:
            model.geom_rgba[reflector_geom_idx] = [1.0, 0.84, 0.0, 0.3]  # Gold color, 30% opacity

        # Keep AstroMesh at final position [-0.4780, 0.8914, 1.5988] in deployed state
        if astromesh_qposadr >= 0:
            data.qpos[astromesh_qposadr:astromesh_qposadr+3] = [-0.4780, 0.8914, 1.5988]

        # Keep solar wings locked in deployed state
        for side in ['left', 'right']:
            for j in wing_indices[side]:
                dof_idx = model.jnt_dofadr[j]
                model.dof_damping[dof_idx] = 5000.0

        # Keep arm in deployed state
        for qpos_idx in arm_qpos_indices:
            data.qpos[qpos_idx] = 0.0

        # Keep AstroMesh in deployed state
        for i in range(6):
            if i < len(astromesh_hinge1_joints) and astromesh_hinge1_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge1_joints[i]]
                j1_min, _ = model.jnt_range[astromesh_hinge1_joints[i]]
                data.qpos[qpos_idx] = j1_min

            if i < len(astromesh_hinge2_joints) and astromesh_hinge2_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge2_joints[i]]
                j2_min, _ = model.jnt_range[astromesh_hinge2_joints[i]]
                data.qpos[qpos_idx] = j2_min

            if i < len(astromesh_hinge3_joints) and astromesh_hinge3_joints[i] >= 0:
                qpos_idx = model.jnt_qposadr[astromesh_hinge3_joints[i]]
                j3_min, _ = model.jnt_range[astromesh_hinge3_joints[i]]
                data.qpos[qpos_idx] = j3_min

        # Keep base at final position: (-0.05, 0.15, +0.20)
        if arm_link_0_body_idx >= 0:
            model.body_pos[arm_link_0_body_idx, 0] = -0.05
            model.body_pos[arm_link_0_body_idx, 1] = 0.15
            model.body_pos[arm_link_0_body_idx, 2] = 0.20

        mujoco.mj_forward(model, data)

    # Add phases with adjusted timing
    animator.add_phase("Initialization", 10.0, phase1_initialization)               # 0-10s: Initial setup
    animator.add_phase("Solar Deployment", 50.0, phase2_solar_deployment)           # 10-60s: Solar wings deploy (far-end-first)
    animator.add_phase("Arm Base Translation", 5.0, phase3_base_translation)       # 60-65s: Base moves from (-0.05, 0.10, +0.20) to (-0.05, 0.15, +0.20)
    animator.add_phase("First Joint Deployment", 5.0, phase3_first_joint)           # 65-70s: First joint rotates 180°, then locks
    animator.add_phase("Other Joints Deployment", 15.0, phase4_arm_deployment)     # 70-85s: Other joints deploy sequentially
    animator.add_phase("AstroMesh Movement", 5.0, phase5_5_astromesh_movement)      # 85-90s: AstroMesh moves: (0,0,-0.2)→(0,0,1.5988)→(-0.4780,0.8914,1.5988)
    animator.add_phase("AstroMesh Deployment", 20.0, phase6_astromesh_deployment) # 90-110s: AstroMesh umbrella ribs deploy at [-0.4780, 0.8914, 1.5988]
    animator.add_phase("Final Stabilization", 15.0, phase7_final_stabilization)      # 110-125s: All systems in deployed state

    # Launch viewer
    if not animator.launch_viewer():
        print("Viewer not available. Exiting.")
        return

    def control_callback(data, time, phase):
        """Control callback - no control input needed."""
        return np.zeros(model.nu) if model.nu > 0 else None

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

    # Print model info for debugging
    print(f"Model info: nv={model.nv}, nq={model.nq}, njnt={model.njnt}")

    # Find manipulator joint indices dynamically
    joint_indices = []
    for i in range(model.njnt):
        joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
        if 'arm' in joint_name.lower() or 'manipulator' in joint_name.lower():
            joint_indices.append(i)
            print(f"Found manipulator joint: {joint_name} (index {i})")

    if not joint_indices:
        print("No manipulator joints found in model. Using solar deployment demo instead.")
        print("Skipping trajectory animation demo.")
        return

    # Create manipulator animator
    from spacedyn.mujoco import ManipulatorAnimator
    animator = ManipulatorAnimator(
        model, data,
        joint_indices=joint_indices,
        fps=30
    )

    # Generate trajectory based on number of joints
    duration = 10.0
    num_points = 100
    num_joints = len(joint_indices)
    trajectory = np.zeros((num_points, num_joints))

    # Figure-8 pattern
    t = np.linspace(0, 2*np.pi, num_points)
    for j in range(num_joints):
        trajectory[:, j] = 0.3 * np.sin(t + j * np.pi/4)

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
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='PySpaceDyn 3D Animation Demo',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python 35_3d_animation_demo.py              # Interactive mode
  python 35_3d_animation_demo.py 0              # Run all demos
  python 35_3d_animation_demo.py 1              # Run Basic Animation only
  python 35_3d_animation_demo.py 3              # Run Mission Animation only
        """
    )
    parser.add_argument(
        'demo',
        nargs='?',
        default=None,
        type=str,
        help='Demo number (0-4), or leave empty for interactive mode'
    )
    args = parser.parse_args()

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

    # Check if demo number was provided as command line argument
    if args.demo is not None:
        # Command line mode
        if args.demo.isdigit():
            choice = args.demo
        else:
            print(f"Invalid demo number: {args.demo}")
            print("Please use a number between 0 and 4.")
            sys.exit(1)

        if choice == "0":
            # Run all demos
            for name, demo_func in demos:
                demo_func()
        elif choice.isdigit() and 1 <= int(choice) <= len(demos):
            demos[int(choice) - 1][1]()
        else:
            print(f"Invalid choice: {choice}")
            print("Please use a number between 0 and 4.")
            sys.exit(1)
    else:
        # Interactive mode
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

    print("\nDemo complete!")


if __name__ == '__main__':
    main()
