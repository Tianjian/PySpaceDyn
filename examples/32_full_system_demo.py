"""Phase 6 Demo: Full System Integration (Simplified Version)

This script demonstrates a SIMPLIFIED integration of:
1. Solar wing deployment (from demo 29)
2. Manipulator deployment (from demo 29)
3. Simulated AstroMesh deployment (placeholder)
4. Simulated joint control (placeholder)

IMPORTANT: This is a simplified demonstration. The actual AstroMesh model
is NOT integrated into the MuJoCo scene due to the complexity of creating
a unified model that combines the space robot and AstroMesh.

To see the full AstroMesh implementation, please refer to:
- Demo 30: Basic AstroMesh deployment (examples/30_astromesh_demo.py)
- Demo 31: Reflector surface display (examples/31_astromesh_reflector.py)
- Demo 33: Rib-end 2 DOF joint control (examples/33_rib_joints_demo.py)

The demo shows a 6-phase animation sequence spanning 105 seconds.

Usage:
    python examples/32_full_system_demo.py
"""

import numpy as np
from spacedyn.models import (
    create_space_robot_with_solar_wings
)
from spacedyn.mujoco import create_mujoco_model_from_satellite

try:
    import mujoco
    import mujoco.viewer
    MUJOCO_AVAILABLE = True
except ImportError:
    MUJOCO_AVAILABLE = False
    print("MuJoCo is not installed. Install it with: pip install mujoco")
    exit(1)


def main():
    """Main demo function."""
    print("=" * 70)
    print("Phase 6 Demo: Full System Integration (Simplified)")
    print("=" * 70)
    print()
    print("This demo shows a SIMPLIFIED space mission:")
    print("  1. Initialization")
    print("  2. Solar wing deployment")
    print("  3. Manipulator deployment")
    print("  4. Simulated AstroMesh deployment (placeholder)")
    print("  5. Simulated reflector display (placeholder)")
    print("  6. Simulated joint control (placeholder)")
    print()
    print("Total duration: 105 seconds")
    print()
    print("=" * 70)
    print("IMPORTANT: This is a simplified demonstration!")
    print("=" * 70)
    print("The actual AstroMesh model is NOT integrated into the MuJoCo scene.")
    print("To see the full AstroMesh implementation, run:")
    print("  - python examples/30_astromesh_demo.py  (Basic deployment)")
    print("  - python examples/31_astromesh_reflector.py  (Reflector display)")
    print("  - python examples/33_rib_joints_demo.py  (2 DOF joints)")
    print("=" * 70)
    print()

    # Create space robot with solar wings and manipulator
    print("Creating space robot model...")
    robot = create_space_robot_with_solar_wings(
        body_mass=120.0,
        arm_dof=4,
        has_solar_wings=True
    )
    print("  ✓ Space robot model created")
    print()

    # Create MuJoCo model from robot
    print("Building MuJoCo model...")
    model, data = create_mujoco_model_from_satellite(robot)
    print("  ✓ MuJoCo model created")
    print(f"  Bodies: {model.nbody}")
    print(f"  Joints: {model.njnt}")
    print()

    # Find joint indices dynamically
    print("Analyzing model joints...")
    wing_indices = {'left': [], 'right': []}
    arm_joint_indices = []

    for i in range(model.njnt):
        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        if joint_name is None:
            continue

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
    print()

    # Store arm joint qpos indices
    arm_qpos_indices = [model.jnt_qposadr[j] for j in arm_joint_indices]

    # Store initial base state
    initial_base_pos = data.qpos[0:3].copy()
    initial_base_quat = data.qpos[3:7].copy()

    # Animation parameters
    total_duration = 105.0  # seconds
    dt = model.opt.timestep
    steps = int(total_duration / dt)

    # Phase timing
    phase1_duration = 5.0    # Initialization
    phase2_duration = 25.0   # Solar deployment
    phase3_duration = 20.0   # Manipulator deployment
    phase4_duration = 25.0  # AstroMesh deployment
    phase5_duration = 10.0  # Reflector display
    phase6_duration = 20.0   # Joint control

    # Phase boundaries
    t1_end = phase1_duration
    t2_end = t1_end + phase2_duration
    t3_end = t2_end + phase3_duration
    t4_end = t3_end + phase4_duration
    t5_end = t4_end + phase5_duration
    t6_end = t5_end + phase6_duration

    print("Starting animation...")
    print()
    print("Phase schedule:")
    print(f"  Phase 1 (Initialization):       0 - {t1_end:.0f}s ({phase1_duration}s)")
    print(f"  Phase 2 (Solar deployment):      {t1_end:.0f} - {t2_end:.0f}s ({phase2_duration}s)")
    print(f"  Phase 3 (Manipulator deploy):    {t2_end:.0f} - {t3_end:.0f}s ({phase3_duration}s)")
    print(f"  Phase 4 (AstroMesh deploy):      {t3_end:.0f} - {t4_end:.0f}s ({phase4_duration}s)")
    print(f"  Phase 5 (Reflector display):    {t4_end:.0f} - {t5_end:.0f}s ({phase5_duration}s)")
    print(f"  Phase 6 (Joint control):         {t5_end:.0f} - {t6_end:.0f}s ({phase6_duration}s)")
    print()
    print("Note: This is a simplified demonstration.")
    print("      Full integration with AstroMesh model is work-in-progress.")
    print()

    with mujoco.viewer.launch_passive(model, data) as viewer:
        current_time = 0.0

        for step in range(steps):
            # Determine current phase
            if current_time < t1_end:
                phase = 1
                phase_progress = current_time / phase1_duration
                phase_name = "Initialization"

                # Reset all components to initial state
                data.qvel[:] = 0.0
                data.qpos[0:3] = initial_base_pos
                data.qpos[3:7] = initial_base_quat

                # Keep wings folded
                for side in ['left', 'right']:
                    for j in wing_indices[side]:
                        qpos_idx = model.jnt_qposadr[j]
                        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
                        if joint_name is None:
                            continue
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

                # Keep arm folded
                for qpos_idx in arm_qpos_indices:
                    data.qpos[qpos_idx] = np.pi

            elif current_time < t2_end:
                phase = 2
                phase_progress = (current_time - t1_end) / phase2_duration
                phase_name = "Solar Deployment"

                # Reset velocities
                data.qvel[:] = 0.0
                data.qpos[0:3] = initial_base_pos
                data.qpos[3:7] = initial_base_quat

                # Solar wing deployment (far-end-first strategy)
                for side in ['left', 'right']:
                    for j in wing_indices[side]:
                        qpos_idx = model.jnt_qposadr[j]
                        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
                        if joint_name is None:
                            continue

                        if 'deployment' in joint_name.lower():
                            # Deployment joint: 0° → π/2 (90°)
                            smooth_prog = phase_progress * phase_progress * (3 - 2 * phase_progress)
                            deploy_progress = min(1.0, smooth_prog * 2.0)
                            data.qpos[qpos_idx] = deploy_progress * (np.pi / 2)

                        elif 'hinge' in joint_name.lower():
                            # Extract hinge index
                            hinge_idx = -1
                            for idx in range(10):
                                if f'hinge{idx}_' in joint_name:
                                    hinge_idx = idx
                                    break

                            if hinge_idx >= 0:
                                # Far-end-first deployment
                                start_delays = [0.54, 0.45, 0.36, 0.27, 0.18, 0.09, 0.0]
                                speed_factors = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]

                                if hinge_idx < len(start_delays):
                                    start_delay = start_delays[hinge_idx]
                                    speed_factor = speed_factors[hinge_idx]

                                    if phase_progress > start_delay:
                                        effective_prog = (phase_progress - start_delay) / (1.0 - start_delay)
                                        hinge_progress = min(1.0, effective_prog * speed_factor)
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

                # Keep arm folded
                for qpos_idx in arm_qpos_indices:
                    data.qpos[qpos_idx] = np.pi

            elif current_time < t3_end:
                phase = 3
                phase_progress = (current_time - t2_end) / phase3_duration
                phase_name = "Manipulator Deployment"

                # Reset velocities
                data.qvel[:] = 0.0
                data.qpos[0:3] = initial_base_pos
                data.qpos[3:7] = initial_base_quat

                # Keep wings deployed
                for side in ['left', 'right']:
                    for j in wing_indices[side]:
                        qpos_idx = model.jnt_qposadr[j]
                        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
                        if joint_name is None:
                            continue
                        if 'deployment' in joint_name.lower():
                            data.qpos[qpos_idx] = np.pi / 2
                        elif 'hinge' in joint_name.lower():
                            data.qpos[qpos_idx] = 0.0

                # Manipulator deployment
                # Sequential deployment with cascade effect
                for j_idx, qpos_idx in enumerate(arm_qpos_indices):
                    delay = j_idx * 0.2
                    local_progress = np.clip((phase_progress * phase3_duration - delay) / (phase3_duration - delay), 0, 1)
                    smooth_progress = local_progress * local_progress * (3 - 2 * local_progress)
                    data.qpos[qpos_idx] = np.pi - smooth_progress * np.pi

            elif current_time < t4_end:
                phase = 4
                phase_progress = (current_time - t3_end) / phase4_duration
                phase_name = "AstroMesh Deployment (Simulated)"

                # Reset velocities
                data.qvel[:] = 0.0
                data.qpos[0:3] = initial_base_pos
                data.qpos[3:7] = initial_base_quat

                # Keep wings deployed
                for side in ['left', 'right']:
                    for j in wing_indices[side]:
                        qpos_idx = model.jnt_qposadr[j]
                        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
                        if joint_name is None:
                            continue
                        if 'deployment' in joint_name.lower():
                            data.qpos[qpos_idx] = np.pi / 2
                        elif 'hinge' in joint_name.lower():
                            data.qpos[qpos_idx] = 0.0

                # Keep manipulator in deployed position (simulating AstroMesh deployment)
                for qpos_idx in arm_qpos_indices:
                    data.qpos[qpos_idx] = 0.0

            elif current_time < t5_end:
                phase = 5
                phase_progress = (current_time - t4_end) / phase5_duration
                phase_name = "Reflector Display (Simulated)"

                # All systems in deployed state
                data.qvel[:] = 0.0
                data.qpos[0:3] = initial_base_pos
                data.qpos[3:7] = initial_base_quat

                # Keep wings deployed
                for side in ['left', 'right']:
                    for j in wing_indices[side]:
                        qpos_idx = model.jnt_qposadr[j]
                        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
                        if joint_name is None:
                            continue
                        if 'deployment' in joint_name.lower():
                            data.qpos[qpos_idx] = np.pi / 2
                        elif 'hinge' in joint_name.lower():
                            data.qpos[qpos_idx] = 0.0

                # Keep manipulator in deployed position
                for qpos_idx in arm_qpos_indices:
                    data.qpos[qpos_idx] = 0.0

            else:
                phase = 6
                phase_progress = (current_time - t5_end) / phase6_duration
                phase_name = "Joint Control (Simulated)"

                # Simulated joint control motion
                data.qvel[:] = 0.0
                data.qpos[0:3] = initial_base_pos
                data.qpos[3:7] = initial_base_quat

                # Keep wings deployed
                for side in ['left', 'right']:
                    for j in wing_indices[side]:
                        qpos_idx = model.jnt_qposadr[j]
                        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
                        if joint_name is None:
                            continue
                        if 'deployment' in joint_name.lower():
                            data.qpos[qpos_idx] = np.pi / 2
                        elif 'hinge' in joint_name.lower():
                            data.qpos[qpos_idx] = 0.0

                # Simulate joint control by moving end-effector
                # First joint oscillates to simulate pointing
                if len(arm_qpos_indices) > 0:
                    base_joint_idx = arm_qpos_indices[0]
                    oscillation = np.sin(phase_progress * 2 * np.pi) * 0.3
                    data.qpos[base_joint_idx] = oscillation

                # Other joints stay at 0
                for qpos_idx in arm_qpos_indices[1:]:
                    data.qpos[qpos_idx] = 0.0

            # Step simulation
            mujoco.mj_step(model, data)

            # Update viewer
            viewer.sync()

            # Print status every 2 seconds
            if step % int(2.0 / dt) == 0:
                print(f"  Time: {current_time:5.1f}s | Phase {phase}: {phase_name} ({phase_progress*100:5.1f}%)")

            current_time += dt

        print("\n✓ Animation completed")
        print()
        print("Phase 6 Demo finished successfully!")
        print()
        print("=" * 70)
        print("Summary (Simplified Demonstration):")
        print("=" * 70)
        print("  ✓ Space robot model created")
        print("  ✓ Solar wing deployment demonstrated")
        print("  ✓ Manipulator deployment demonstrated")
        print("  ⚠️  Simulated AstroMesh deployment (placeholder)")
        print("  ⚠️  Simulated joint control (placeholder)")
        print()
        print("=" * 70)
        print("IMPORTANT: This is NOT the full integration!")
        print("=" * 70)
        print("The actual AstroMesh model is NOT rendered in this demo.")
        print()
        print("For complete AstroMesh implementation, please run:")
        print("  1. examples/30_astromesh_demo.py")
        print("     → Shows umbrella rib deployment")
        print()
        print("  2. examples/31_astromesh_reflector.py")
        print("     → Shows golden parabolic reflector surface")
        print()
        print("  3. examples/33_rib_joints_demo.py")
        print("     → Shows 2 DOF rib-end joint control")
        print()
        print("To achieve full integration (space robot + AstroMesh),")
        print("we need to:")
        print("  - Create a unified MuJoCo model")
        print("  - Attach AstroMesh Hub to manipulator end-effector")
        print("  - Connect 2 DOF joints between manipulator and AstroMesh")
        print("=" * 70)
        print()


if __name__ == "__main__":
    main()
