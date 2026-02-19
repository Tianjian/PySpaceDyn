"""Example 30: AstroMesh Reflector Antenna Demo

Demonstrates the AstroMesh reflector antenna with deployable truss ring.
This is an independent demo that shows the antenna deployment without
attachment to a robotic arm.

Usage:
    python examples/30_astromesh_demo.py
"""

import numpy as np
from spacedyn.models.astromesh_config import AstroMeshConfig, TrussSegmentConfig
from spacedyn.models.astromesh_truss import TrussSegment, AstroMeshTruss
from spacedyn.mujoco.astromesh_builder import create_astromesh_model
import mujoco


def print_config_info(config: AstroMeshConfig):
    """Print configuration information."""
    print("\n" + "="*60)
    print("AstroMesh Configuration")
    print("="*60)
    print(f"Reflector size: {config.reflector_major_axis}m × {config.reflector_minor_axis}m")
    print(f"Truss segments: {config.truss_segments}")
    print(f"Truss radius: {config.truss_radius:.4f} m")
    print(f"Truss segment length: {config.truss_segment_length:.4f} m")
    print(f"Deployment duration: {config.deployment_duration} s")
    print("="*60)


def test_truss_logic():
    """Test truss logic without MuJoCo."""
    print("\n" + "="*60)
    print("Testing AstroMesh Truss Logic")
    print("="*60)

    config = AstroMeshConfig()
    print_config_info(config)

    # Create truss segments
    segment_configs = [
        TrussSegmentConfig(
            index=i,
            segment_length=config.truss_segment_length,
            segment_mass=config.truss_mass,
            hinge_angle_range=config.hinge_angle_range,
            hinge_stiffness=config.hinge_stiffness,
            hinge_damping=config.hinge_damping,
        )
        for i in range(config.truss_segments)
    ]

    segments = [TrussSegment(cfg) for cfg in segment_configs]
    truss = AstroMeshTruss(segments, radius=config.truss_radius)

    print(f"\nTruss created: {truss}")
    print(f"Segment angles: {truss.get_segment_angles()}")

    # Test deployment
    print("\nDeployment test:")
    print(f"  Initial deployment: {truss.get_overall_deployment_ratio():.2%}")
    print(f"  Is stowed: {truss.is_fully_stowed()}")

    # Half deployment
    truss.set_all_hinge_angles(np.pi / 2)
    print(f"  Half deployment: {truss.get_overall_deployment_ratio():.2%}")
    print(f"  Is deployed: {truss.is_fully_deployed()}")

    # Full deployment
    truss.set_all_hinge_angles(np.pi)
    print(f"  Full deployment: {truss.get_overall_deployment_ratio():.2%}")
    print(f"  Is deployed: {truss.is_fully_deployed()}")


def test_mujoco_model():
    """Test MuJoCo model creation."""
    print("\n" + "="*60)
    print("Testing MuJoCo Model Creation")
    print("="*60)

    config = AstroMeshConfig()

    try:
        model = create_astromesh_model(config)

        print(f"\nMuJoCo model created successfully!")
        print(f"  Bodies: {model.nbody}")
        print(f"  Joints: {model.njnt}")
        print(f"  Geoms: {model.ngeom}")

        # Print body names
        print("\nBody names:")
        for i in range(model.nbody):
            body_name = model.names[model.name_bodyadr[i]:].split(b'\x00')[0].decode('utf-8')
            print(f"  {i}: {body_name}")

        # Print joint names
        print("\nJoint names:")
        for i in range(model.njnt):
            joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
            jnt_range = model.jnt_range[i] if model.jnt_limited[i] else "Unlimited"
            print(f"  {i}: {joint_name} (range: {jnt_range})")

        # Identify truss joints
        print("\nTruss hinge joints:")
        truss_joint_indices = []
        for i in range(model.njnt):
            joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
            if 'segment_' in joint_name and '_joint' in joint_name:
                truss_joint_indices.append(i)
                print(f"  Found: {joint_name} (idx={i})")

        return model, truss_joint_indices

    except Exception as e:
        print(f"\nError creating MuJoCo model: {e}")
        import traceback
        traceback.print_exc()
        return None, []


def demo_deployment_animation():
    """Run deployment animation."""
    print("\n" + "="*60)
    print("AstroMesh Deployment Animation")
    print("="*60)

    config = AstroMeshConfig()

    try:
        # Create MuJoCo model
        model = create_astromesh_model(config)
        data = mujoco.MjData(model)

        # Find truss hinge joints (deployment hinges)
        truss_joint_indices = []
        for i in range(model.njnt):
            joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
            if 'segment_' in joint_name and '_joint' in joint_name:
                truss_joint_indices.append(i)

        print(f"\nFound {len(truss_joint_indices)} truss hinge joints")

        # Deployment animation parameters
        fps = 30
        duration = config.deployment_duration
        total_frames = int(duration * fps)

        print(f"\nAnimating deployment for {duration} seconds ({total_frames} frames)")
        print("Close the viewer window to stop early.")

        # Launch viewer
        print("\nLaunching 3D viewer...")
        print("Press Ctrl+C in terminal or close the viewer window to exit.")

        # Use mujoco viewer
        try:
            from mujoco import viewer as mj_viewer
            viewer = mj_viewer.launch_passive(model, data)

            print(f"Viewer type: {type(viewer)}")
            print(f"Viewer created successfully: {viewer is not None}")

            try:
                for frame in range(total_frames):
                    # Calculate progress (0 to 1)
                    progress = frame / total_frames

                    # Smoothstep interpolation
                    smooth_progress = progress * progress * (3 - 2 * progress)

                    # Set hinge angles (all joints deploy together)
                    target_angle = smooth_progress * np.pi
                    for joint_idx in truss_joint_indices:
                        qpos_idx = model.jnt_qposadr[joint_idx]
                        data.qpos[qpos_idx] = target_angle

                    # Step simulation
                    mujoco.mj_step(model, data)

                    # Update viewer
                    viewer.sync()

                    # Print progress
                    if frame % 10 == 0:
                        print(f"  Progress: {progress*100:.1f}% (Angle: {target_angle*180/np.pi:.1f}°)")

                print("\nDeployment complete!")
                print("Viewer will remain open. Close the window or press Ctrl+C to exit.")

                # Keep viewer open but don't step simulation (just sync)
                # This prevents numerical instability
                print("Entering hold loop...")
                while True:
                    viewer.sync()

            except KeyboardInterrupt:
                print("\nExiting viewer...")

        except Exception as e:
            print(f"\nViewer error: {e}")
            import traceback
            traceback.print_exc()
            print("Running simulation without visualization...")
            # Run simulation without viewer
            for frame in range(total_frames):
                # Calculate progress (0 to 1)
                progress = frame / total_frames

                # Smoothstep interpolation
                smooth_progress = progress * progress * (3 - 2 * progress)

                # Set hinge angles (all joints deploy together)
                target_angle = smooth_progress * np.pi
                for joint_idx in truss_joint_indices:
                    qpos_idx = model.jnt_qposadr[joint_idx]
                    data.qpos[qpos_idx] = target_angle

                # Step simulation
                mujoco.mj_step(model, data)

                # Print progress
                if frame % 30 == 0:
                    print(f"  Progress: {progress*100:.1f}% (Angle: {target_angle*180/np.pi:.1f}°)")

            print("Simulation complete.")

    except Exception as e:
        print(f"\nError during animation: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Run AstroMesh demo."""
    print("\n" + "="*60)
    print("PySpaceDyn AstroMesh Reflector Antenna Demo")
    print("="*60)

    # Test 1: Truss logic
    test_truss_logic()

    # Test 2: MuJoCo model creation
    model, joint_indices = test_mujoco_model()

    if model is None:
        print("\nSkipping animation demo (model creation failed).")
        return

    # Test 3: Deployment animation
    print("\n" + "="*60)
    print("Run Deployment Animation?")
    print("="*60)
    print("This will launch a 3D viewer showing the truss deployment.")
    print("Press Enter to continue or Ctrl+C to cancel...")

    try:
        input()
    except (EOFError, KeyboardInterrupt):
        print("\nSkipping animation demo.")
        return

    demo_deployment_animation()

    print("\n" + "="*60)
    print("Demo Complete!")
    print("="*60)


if __name__ == '__main__':
    main()
