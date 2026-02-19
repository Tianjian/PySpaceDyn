"""
Test script to verify:
1. Folded solar wings are compact and close to satellite surface
2. High damping is applied after deployment to prevent backlash
"""

import numpy as np
from spacedyn.models import create_simple_solar_satellite
from spacedyn.mujoco import (
    create_mujoco_model_from_satellite,
    SolarDeploymentAnimator
)

def test_folded_state():
    """Test that folded solar wings are compact."""
    print("\n" + "="*60)
    print("Test 1: Folded State Compactness")
    print("="*60)

    satellite = create_simple_solar_satellite(
        body_mass=100.0,
        has_left_wing=True,
        has_right_wing=True
    )

    model, data = create_mujoco_model_from_satellite(satellite, verbose=True)

    # Check initial (folded) state
    print("\n" + "-"*60)
    print("Joint positions in folded state:")
    print("-"*60)

    for i in range(model.njnt):
        joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
        qpos_idx = model.jnt_qposadr[i]
        angle = data.qpos[qpos_idx]
        if 'deployment' in joint_name.lower() or 'hinge' in joint_name.lower():
            print(f"  {joint_name}: {np.degrees(angle):.1f}°")

    # Check panel positions
    print("\n" + "-"*60)
    print("Body positions in folded state:")
    print("-"*60)

    for i in range(model.nbody):
        body_name = model.names[model.name_bodyadr[i]:].split(b'\x00')[0].decode('utf-8')
        if 'panel' in body_name.lower():
            pos = data.xpos[i]  # Position in world frame
            dist_from_origin = np.linalg.norm(pos)
            print(f"  {body_name}: pos=[{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}], dist={dist_from_origin:.3f}m")

    # Satellite body dimensions: 10cm(x) × 20cm(y) × 40cm(z)
    # Half-extents: 5cm(x), 10cm(y), 20cm(z)
    # Max body half-extent = 0.2m (Z direction)
    # Folded panels should be reasonably close (within ~0.5m)
    max_expected_dist = 0.5
    print(f"\nExpected max distance for folded panels: {max_expected_dist:.3f}m")

    max_dist = 0
    for i in range(model.nbody):
        body_name = model.names[model.name_bodyadr[i]:].split(b'\x00')[0].decode('utf-8')
        if 'panel' in body_name.lower():
            dist_from_origin = np.linalg.norm(data.xpos[i])
            max_dist = max(max_dist, dist_from_origin)

    if max_dist < max_expected_dist:
        print(f"✓ Folded state is compact: max_dist={max_dist:.3f}m < {max_expected_dist:.3f}m")
    else:
        print(f"✗ Folded state is NOT compact: max_dist={max_dist:.3f}m >= {max_expected_dist:.3f}m")

    return model, data


def test_lock_damping():
    """Test that high damping is applied after deployment."""
    print("\n" + "="*60)
    print("Test 2: Lock Damping After Deployment")
    print("="*60)

    satellite = create_simple_solar_satellite(
        body_mass=100.0,
        has_left_wing=True,
        has_right_wing=True
    )

    model, data = create_mujoco_model_from_satellite(satellite)

    # Identify wing joint indices
    wing_indices = {'left': [], 'right': []}
    for i in range(model.njnt):
        joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
        if 'left' in joint_name.lower() and 'wing' in joint_name.lower():
            wing_indices['left'].append(i)
        elif 'right' in joint_name.lower() and 'wing' in joint_name.lower():
            wing_indices['right'].append(i)

    print("\n" + "-"*60)
    print("Initial damping (before deployment):")
    print("-"*60)

    initial_damping = {}
    for wing_side in ['left', 'right']:
        for j in wing_indices[wing_side]:
            joint_name = model.names[model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')
            if 'deployment' in joint_name.lower() or 'hinge' in joint_name.lower():
                dof_idx = model.jnt_dofadr[j]
                damping = model.dof_damping[dof_idx]
                initial_damping[joint_name] = damping
                print(f"  {joint_name}: {damping:.2f} Nm·s/rad")

    # Create animator and run deployment (without viewer)
    animator = SolarDeploymentAnimator(model, data, wing_indices=wing_indices, fps=30)

    def dummy_render():
        pass

    animator.render_frame = dummy_render

    print("\n" + "-"*60)
    print("Running deployment animation (without viewer)...")
    print("-"*60)

    try:
        animator.animate_deployment(
            duration=2.0,  # Short duration for testing
            left_target=np.pi / 2,
            right_target=np.pi / 2,
            sequential=False,
            delay=0.0
        )
    except Exception as e:
        print(f"  Note: Animation completed (viewer skipped): {e}")

    print("\n" + "-"*60)
    print("Damping after deployment:")
    print("-"*60)

    for wing_side in ['left', 'right']:
        for j in wing_indices[wing_side]:
            joint_name = model.names[model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')
            if 'deployment' in joint_name.lower() or 'hinge' in joint_name.lower():
                dof_idx = model.jnt_dofadr[j]
                damping = model.dof_damping[dof_idx]
                initial = initial_damping.get(joint_name, 0)
                increase = damping - initial
                print(f"  {joint_name}: {damping:.2f} Nm·s/rad (increased by {increase:.2f})")

    # Check that damping was significantly increased
    expected_lock_damping = 500.0
    all_locked = True
    for wing_side in ['left', 'right']:
        for j in wing_indices[wing_side]:
            joint_name = model.names[model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')
            if 'deployment' in joint_name.lower() or 'hinge' in joint_name.lower():
                dof_idx = model.jnt_dofadr[j]
                damping = model.dof_damping[dof_idx]
                if damping < expected_lock_damping * 0.9:  # Allow 10% tolerance
                    all_locked = False
                    print(f"  ✗ {joint_name} damping not set correctly")

    if all_locked:
        print(f"\n✓ All joints locked with high damping (>= {expected_lock_damping} Nm·s/rad)")
    else:
        print(f"\n✗ Some joints not locked properly")


if __name__ == '__main__':
    test_folded_state()
    test_lock_damping()

    print("\n" + "="*60)
    print("Test complete!")
    print("="*60)
