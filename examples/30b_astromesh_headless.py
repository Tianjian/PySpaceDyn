"""Example 30b: AstroMesh Demo - No Viewer

AstroMesh demo without GUI for headless environments.
This version runs the simulation and prints output without 3D visualization.

Usage:
    python examples/30b_astromesh_headless.py
"""

import numpy as np
from spacedyn.models.astromesh_config import AstroMeshConfig
from spacedyn.models.astromesh_truss import TrussSegment, AstroMeshTruss
from spacedyn.mujoco.astromesh_builder import create_astromesh_model
import mujoco


def run_deployment_simulation():
    """Run deployment simulation without viewer."""
    print("\n" + "="*60)
    print("AstroMesh Deployment Simulation (Headless)")
    print("="*60)

    config = AstroMeshConfig()
    print_config_info(config)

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

    print(f"\nRunning deployment simulation for {duration} seconds ({total_frames} frames)")

    # Track deployment progress
    print("\n" + "-"*60)
    print("Deployment Progress:")
    print("-"*60)
    print(f"{'Frame':<10} {'Time (s)':<12} {'Progress':<12} {'Angle (deg)':<12}")
    print("-"*60)

    # Run simulation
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

        # Print status every 30 frames (1 second)
        if frame % 30 == 0:
            time_s = frame / fps
            print(f"{frame:<10} {time_s:<12.2f} {progress*100:<11.1f}% {target_angle*180/np.pi:<12.1f}")

    # Final state
    print("-"*60)
    print(f"{'Deployment complete!':<60}")
    print("-"*60)
    print(f"\nFinal configuration:")
    print(f"  Truss deployment: {100.0}%")
    print(f"  Hinge angle: {180.0:.1f}°")
    print(f"  Simulation time: {duration:.1f}s")

    # Print joint states
    print(f"\nJoint states:")
    for i, joint_idx in enumerate(truss_joint_indices):
        joint_name = model.names[model.name_jntadr[joint_idx]:].split(b'\x00')[0].decode('utf-8')
        qpos_idx = model.jnt_qposadr[joint_idx]
        angle = data.qpos[qpos_idx]
        print(f"  {joint_name}: {angle*180/np.pi:.1f}°")


def print_config_info(config: AstroMeshConfig):
    """Print configuration information."""
    print("\n" + "-"*60)
    print("AstroMesh Configuration")
    print("-"*60)
    print(f"Reflector size: {config.reflector_major_axis}m × {config.reflector_minor_axis}m")
    print(f"Truss segments: {config.truss_segments}")
    print(f"Truss radius: {config.truss_radius:.4f} m")
    print(f"Truss segment length: {config.truss_segment_length:.4f} m")
    print(f"Deployment duration: {config.deployment_duration} s")
    print("-"*60)


def main():
    """Run headless AstroMesh demo."""
    print("\n" + "="*60)
    print("PySpaceDyn AstroMesh Reflector Antenna Demo (Headless)")
    print("="*60)
    print("\nThis demo runs the AstroMesh deployment simulation")
    print("without requiring a 3D viewer.")
    print("Useful for headless environments or Wayland display systems.")

    run_deployment_simulation()

    print("\n" + "="*60)
    print("Simulation Complete!")
    print("="*60)


if __name__ == '__main__':
    main()
