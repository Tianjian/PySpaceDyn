"""
Example 36: AstroMesh Move and Deploy Animation

Demonstrates AstroMesh movement from -0.2m to 1.0m, followed by deployment.

Usage:
    python examples/36_astromesh_move_deploy.py
"""

import numpy as np
from spacedyn.models import create_space_robot_with_solar_wings
from spacedyn.mujoco import create_mujoco_model_from_satellite
from spacedyn.mujoco.animation import create_astromesh_animator


def main():
    print("\n" + "="*60)
    print("Example 36: AstroMesh Move and Deploy Animation")
    print("="*60)

    # Create satellite with AstroMesh
    print("\nCreating space robot with AstroMesh...")
    robot = create_space_robot_with_solar_wings(
        body_mass=120.0,
        arm_dof=4,
        has_solar_wings=True
    )

    # Create MuJoCo model with AstroMesh
    print("Creating MuJoCo model...")
    model, data = create_mujoco_model_from_satellite(
        robot,
        include_astromesh=True,
        astromesh_offset=2.0,  # This will be overridden by the fixed -0.2 in XML
        verbose=False
    )

    # Verify initial position
    hub_body_id = 0  # First body after base should be astromesh_hub
    hub_name = model.names[model.name_bodyadr[hub_body_id]:].split(b'\x00')[0].decode('utf-8')
    print(f"\nInitial AstroMesh Hub: {hub_name}")
    print(f"Initial position: {data.qpos[0:3]}")

    # Create animator
    print("\nCreating AstroMesh animator...")
    animator = create_astromesh_animator(model, data, fps=30)

    # Launch viewer
    if not animator.launch_viewer():
        print("Viewer not available. Exiting.")
        return

    # Get AstroMesh joint info
    print(f"\nAstroMesh joints found: {len(animator.astromesh_joint_indices)}")

    # Reset to stowed state
    print("\nResetting to stowed state...")
    animator.set_astromesh_deployment(0.0)  # 0% deployed = stowed
    animator.set_astromesh_position(-0.2)   # Start at -0.2m
    animator.render_frame()

    # Run animation
    print("\nStarting animation...")
    print("  - Phase 1: Move from -0.2m to 1.0m (5 seconds)")
    print("  - Phase 2: Deploy ribs at 1.0m position (10 seconds)")

    try:
        animator.animate_move_and_deploy(
            start_z=-0.2,
            end_z=1.0,
            move_duration=5.0,
            deploy_duration=10.0
        )

        print("\nAnimation complete!")
        print("Press Ctrl+C to exit...")

        # Keep viewer open
        import time
        while True:
            time.sleep(1)

    except KeyboardInterrupt:
        print("\nAnimation interrupted by user.")


if __name__ == "__main__":
    main()
