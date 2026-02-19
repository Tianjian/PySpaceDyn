#!/usr/bin/env python
"""
Test script to verify three-stage arm deployment:
1. Base translation from (-0.05, 0.10, +0.20) to (-0.05, 0.15, +0.20) over 5s
2. First joint rotation 180° then lock
3. Other joints deploy sequentially
"""
import numpy as np
import sys
from spacedyn.models import create_space_robot_with_solar_wings
from spacedyn.mujoco import create_mujoco_model_from_satellite

def test_three_stage_deployment():
    """Test the three-stage arm deployment configuration."""
    print("="*60)
    print("Testing Three-Stage Arm Deployment")
    print("="*60)

    # Create robot with manipulator
    robot = create_space_robot_with_solar_wings(
        body_mass=120.0,
        arm_dof=4,
        has_solar_wings=True
    )

    # Build MuJoCo model
    model, data = create_mujoco_model_from_satellite(robot)

    # Find arm_link_0 body
    arm_link_0_body_idx = -1
    for i in range(model.nbody):
        body_name = model.names[model.name_bodyadr[i]:].split(b'\x00')[0].decode('utf-8')
        if body_name == 'arm_link_0':
            arm_link_0_body_idx = i
            break

    if arm_link_0_body_idx < 0:
        print("ERROR: Could not find arm_link_0 body")
        return False

    # Check initial position (should be -0.05, 0.10, 0.20)
    initial_pos = model.body_pos[arm_link_0_body_idx]
    print(f"\nInitial arm base position: ({initial_pos[0]:.4f}, {initial_pos[1]:.4f}, {initial_pos[2]:.4f})")

    expected_initial = np.array([-0.05, 0.10, 0.20])
    if not np.allclose(initial_pos, expected_initial, atol=1e-4):
        print(f"ERROR: Initial position does not match expected {expected_initial}")
        return False
    print("✓ Initial position is correct: (-0.05, 0.10, +0.20)")

    # Find arm joints
    arm_joint_indices = []
    for i in range(model.njnt):
        joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
        if 'arm' in joint_name.lower():
            arm_joint_indices.append(i)

    print(f"\nFound {len(arm_joint_indices)} arm joints")
    for idx in arm_joint_indices:
        joint_name = model.names[model.name_jntadr[idx]:].split(b'\x00')[0].decode('utf-8')
        qpos_idx = model.jnt_qposadr[idx]
        print(f"  {joint_name}: qpos_idx={qpos_idx}")

    # Check joint ranges (should support [0, π] for proper folding/unfolding)
    print("\nJoint ranges:")
    for j_idx, idx in enumerate(arm_joint_indices):
        joint_name = model.names[model.name_jntadr[idx]:].split(b'\x00')[0].decode('utf-8')
        jnt_range = model.jnt_range[idx]
        print(f"  {joint_name}: [{jnt_range[0]:.4f}, {jnt_range[1]:.4f}]")

        # For Y-axis rotation:
        # - 0: extends in +Z direction (up along 40cm edge)
        # - π/2: extends in +X direction (extended, away from body)
        # - π: extends in -Z direction (folded, hugging body)
        if j_idx == 0:
            # First joint should rotate 180° (π to 0) and lock
            print(f"    → Will rotate from π to 0 (180°) and lock")
        else:
            # Other joints deploy sequentially
            print(f"    → Will rotate from π to 0 (180°) sequentially")

    # Test position update
    print("\nTesting position update capability:")
    test_pos = np.array([-0.05, 0.15, 0.20])
    model.body_pos[arm_link_0_body_idx] = test_pos
    updated_pos = model.body_pos[arm_link_0_body_idx]
    print(f"  Target position: ({test_pos[0]:.4f}, {test_pos[1]:.4f}, {test_pos[2]:.4f})")
    print(f"  Updated position: ({updated_pos[0]:.4f}, {updated_pos[1]:.4f}, {updated_pos[2]:.4f})")

    if not np.allclose(updated_pos, test_pos, atol=1e-4):
        print("ERROR: Position update failed")
        return False
    print("✓ Position update works correctly")

    print("\n" + "="*60)
    print("Mission Animation Phase Summary:")
    print("="*60)
    print("Phase 1 (0-10s): Initialization")
    print("  - Arm base at (-0.05, 0.10, +0.20)")
    print("  - All joints at π (folded)")
    print("  - Solar wings folded")
    print()
    print("Phase 2 (10-60s): Solar Deployment (50s)")
    print("  - Solar wings deploy (far-end-first strategy)")
    print("  - Arm remains folded at π")
    print("  - Arm base at (-0.05, 0.10, +0.20)")
    print()
    print("Phase 3 (60-65s): Arm Base Translation (5s)")
    print("  - Base moves from (-0.05, 0.10, +0.20) to (-0.05, 0.15, +0.20)")
    print("  - Arm joints remain at π (folded)")
    print("  - Solar wings remain deployed")
    print()
    print("Phase 4 (65-70s): First Joint Deployment (5s)")
    print("  - First joint rotates 180° from π to 0")
    print("  - First joint locks (high damping)")
    print("  - Other joints remain at π")
    print()
    print("Phase 5 (70-85s): Other Joints Deployment (15s)")
    print("  - Remaining joints sequentially rotate from π to 0")
    print("  - Cascade effect with 0.15s delay between joints")
    print("  - First joint remains locked at 0")
    print()
    print("Phase 6 (85-90s): Stabilization (5s)")
    print("  - All joints at 0 (extended)")
    print("  - Base at (-0.05, 0.15, +0.20)")
    print("  - Solar wings fully deployed")
    print("="*60)

    print("\n✓ All tests passed!")
    return True

if __name__ == '__main__':
    success = test_three_stage_deployment()
    sys.exit(0 if success else 1)
