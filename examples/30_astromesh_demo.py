"""Example 30: AstroMesh Umbrella-Style Reflector Antenna Demo

Demonstrates AstroMesh reflector antenna with deployable umbrella-style ribs.
This is an independent demo that shows antenna deployment without
attachment to a robotic arm.

Based on the verified working implementation in test_deployment_v2.py.

Usage:
    python examples/30_astromesh_demo.py
"""

import numpy as np
import time
from typing import Optional, List, Tuple

import mujoco
import mujoco.viewer

from spacedyn.models.astromesh_config import AstroMeshConfig, UmbrellaRibConfig
from spacedyn.mujoco.umbrella_builder import (
    create_umbrella_astromesh_model,
    set_stowed_state
)


def print_config_info(config: AstroMeshConfig):
    """Print configuration information."""
    print("\n" + "="*60)
    print("AstroMesh Umbrella Configuration")
    print("="*60)

    rib_config = config.rib_config
    if rib_config is None:
        print("Error: rib_config not set!")
        return

    print(f"Reflector size: {config.reflector_major_axis}m × {config.reflector_minor_axis}m")
    print(f"Number of ribs: {config.ribs_count}")
    print(f"Hub radius: {config.hub_radius:.3f} m")
    print(f"Hub mass: {config.hub_mass:.3f} kg")
    print("\nRib Configuration:")
    print(f"  Link lengths: {rib_config.link1_length:.3f}m + {rib_config.link2_length:.3f}m + {rib_config.link3_length:.3f}m")
    print(f"  Link radius: {rib_config.link_radius*1000:.1f} mm")
    print(f"  Link mass: {rib_config.link_mass:.3f} kg (per link)")
    print(f"  Total rib length: {rib_config.link1_length + rib_config.link2_length + rib_config.link3_length:.3f} m")
    print("="*60)


def print_coordinate_system_info(model: mujoco.MjModel, data: mujoco.MjData, body_name: str):
    """Print coordinate system information for a body.

    Args:
        model: MuJoCo model
        data: MuJoCo data
        body_name: Name of body
    """
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        print(f"Warning: Body '{body_name}' not found")
        return

    pos = data.xpos[body_id]
    mat = data.xmat[body_id].reshape(3, 3)

    print(f"\n{'='*50}")
    print(f"HUB COORDINATE SYSTEM (Body: {body_name})")
    print(f"{'='*50}")
    print(f"Position (origin):")
    print(f"  X: {pos[0]:.6f}  Y: {pos[1]:.6f}  Z: {pos[2]:.6f}")
    print(f"\nAxes orientation (direction vectors):")
    print(f"  X-axis (RED):   [{mat[0, 0]:6.3f}, {mat[1, 0]:6.3f}, {mat[2, 0]:6.3f}]")
    print(f"  Y-axis (GREEN): [{mat[0, 1]:6.3f}, {mat[1, 1]:6.3f}, {mat[2, 1]:6.3f}]")
    print(f"  Z-axis (BLUE):  [{mat[0, 2]:6.3f}, {mat[1, 2]:6.3f}, {mat[2, 2]:6.3f}]")
    print(f"{'='*50}")


def create_default_config() -> AstroMeshConfig:
    """Create default AstroMesh configuration for umbrella-style ribs.

    Returns:
        AstroMeshConfig instance with UmbrellaRibConfig
    """
    # Umbrella rib configuration (same as test_deployment_v2.py)
    rib_config = UmbrellaRibConfig(
        link1_length=0.30,      # 30 cm
        link2_length=0.30,      # 30 cm
        link3_length=0.30,      # 30 cm
        link_radius=0.015,      # 1.5 cm
        link_mass=0.05,         # 50 g per link
        hinge1_angle_range=(0.0, 1.5),  # [rad] (0° to 86°)
        hinge2_angle_range=(0.0, 1.5),
        hinge3_angle_range=(0.0, 1.5)
    )

    # AstroMesh configuration
    config = AstroMeshConfig(
        # Reflector dimensions
        reflector_major_axis=1.2,      # Long axis [m]
        reflector_minor_axis=0.6,      # Short axis [m]

        # Umbrella ribs
        ribs_count=6,
        rib_config=rib_config,

        # Hub
        hub_radius=0.06,               # Hub radius [m] (6 cm)
        hub_mass=0.2,                  # Hub mass [kg]

        # Deployment timing
        deployment_duration=13.0,      # [s]
    )

    return config


def test_model_creation():
    """Test MuJoCo model creation."""
    print("\n" + "="*60)
    print("Testing MuJoCo Model Creation")
    print("="*60)

    config = create_default_config()
    print_config_info(config)

    try:
        model = create_umbrella_astromesh_model(config)

        print(f"\n✓ MuJoCo model created successfully!")
        print(f"  Bodies: {model.nbody}")
        print(f"  Joints: {model.njnt}")
        print(f"  Geoms: {model.ngeom}")

        # Print rib joint names and ranges
        print("\nRib hinge joints:")
        hinge1_joints = []
        hinge2_joints = []
        hinge3_joints = []

        for i in range(config.ribs_count):
            hinge1_name = f"rib_{i}_hinge1"
            hinge2_name = f"rib_{i}_hinge2"
            hinge3_name = f"rib_{i}_hinge3"

            hinge1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, hinge1_name)
            hinge2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, hinge2_name)
            hinge3_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, hinge3_name)

            if hinge1_id >= 0:
                hinge1_joints.append(hinge1_id)
                j1_min, j1_max = model.jnt_range[hinge1_id]
                print(f"  {hinge1_name}: [{j1_min:.2f}, {j1_max:.2f}]")

            if hinge2_id >= 0:
                hinge2_joints.append(hinge2_id)
                j2_min, j2_max = model.jnt_range[hinge2_id]
                print(f"  {hinge2_name}: [{j2_min:.2f}, {j2_max:.2f}]")

            if hinge3_id >= 0:
                hinge3_joints.append(hinge3_id)
                j3_min, j3_max = model.jnt_range[hinge3_id]
                print(f"  {hinge3_name}: [{j3_min:.2f}, {j3_max:.2f}]")

        print(f"\nFound {len(hinge1_joints)} hinge1 joints, "
              f"{len(hinge2_joints)} hinge2 joints, "
              f"{len(hinge3_joints)} hinge3 joints")

        return model, hinge1_joints, hinge2_joints, hinge3_joints

    except Exception as e:
        print(f"\n✗ Error creating MuJoCo model: {e}")
        import traceback
        traceback.print_exc()
        return None, [], [], []


def run_deployment_animation(
    config: Optional[AstroMeshConfig] = None,
    model: Optional[mujoco.MjModel] = None
):
    """Run deployment animation with three phases.

    Animation sequence:
    1. Static phase: 5 seconds of initial stowed state
    2. Deployment phase: Smooth interpolation from stowed to deployed
    3. Hold phase: Extended observation of deployed state

    Args:
        config: AstroMeshConfig instance (uses default if None)
        model: MuJoCo model (creates new one if None)
    """
    print("\n" + "="*60)
    print("AstroMesh Deployment Animation")
    print("="*60)

    # Create model if not provided
    if model is None:
        if config is None:
            config = create_default_config()
        model = create_umbrella_astromesh_model(config)

    data = mujoco.MjData(model)

    # Set initial state to stowed
    set_stowed_state(model, data)
    mujoco.mj_forward(model, data)

    # Print initial coordinate system information
    print("\n" + "="*60)
    print("INITIAL HUB COORDINATE SYSTEM (STOWED STATE)")
    print("="*60)
    print_coordinate_system_info(model, data, "hub")

    # Get joint indices
    hinge1_joints = []
    hinge2_joints = []
    hinge3_joints = []

    for i in range(config.ribs_count):
        hinge1_joints.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"rib_{i}_hinge1"))
        hinge2_joints.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"rib_{i}_hinge2"))
        hinge3_joints.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"rib_{i}_hinge3"))

    # Animation parameters
    fps = 30
    num_steps = 400  # Deployment animation frames (~13 seconds)
    static_duration = 5.0  # Static phase duration [s]
    static_frames = int(static_duration * fps)
    extra_hold_steps = 1200  # Hold phase frames (20 seconds)
    frame_time = 1.0 / fps

    # Generate animation keyframes
    print("\nGenerating animation keyframes...")
    configs = []

    for step in range(num_steps):
        ratio = step / (num_steps - 1)  # 0 = stowed, 1 = deployed

        cfg = {'hinge1': [], 'hinge2': [], 'hinge3': [], 'ratio': ratio}

        for i in range(config.ribs_count):
            # Get joint range for this rib
            j1_min, j1_max = model.jnt_range[hinge1_joints[i]]
            j2_min, j2_max = model.jnt_range[hinge2_joints[i]]
            j3_min, j3_max = model.jnt_range[hinge3_joints[i]]

            # Interpolate from max (stowed) to min (deployed)
            angle1 = j1_max - ratio * (j1_max - j1_min)
            angle2 = j2_max - ratio * (j2_max - j2_min)
            angle3 = j3_max - ratio * (j3_max - j3_min)

            cfg['hinge1'].append(angle1)
            cfg['hinge2'].append(angle2)
            cfg['hinge3'].append(angle3)

        configs.append(cfg)

    # Add extra frames holding final deployed state
    final_config = configs[-1]
    for _ in range(extra_hold_steps):
        configs.append(final_config)

    print(f"✓ Generated {len(configs)} animation frames")
    print(f"\nAnimation sequence:")
    print(f"  0-5s:     Static initial state (stowed)")
    print(f"  5-18s:    Deployment animation")
    print(f"  18-38s:   Hold final deployed state")
    print(f"  38s+:     Loop back to deployed state")
    print("\nNOTE: In viewer, you can:")
    print("  - Press 'F' to cycle through frame displays (Body/Geom/Inertia)")
    print("  - The BODY frame display shows coordinate axes:")
    print("    * RED = X-axis, GREEN = Y-axis, BLUE = Z-axis")

    # Launch viewer
    print("\nLaunching 3D viewer...")
    print("Close viewer window to exit.")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Enable body frame visualization
        viewer.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
        viewer.opt.label = mujoco.mjtLabel.mjLABEL_BODY

        # Set coordinate system geom diameter
        model.vis.scale.framewidth = 0.03

        viewer.sync()

        # Phase 1: Static phase (5 seconds)
        print("\n" + "="*60)
        print(f"PHASE 1: STATIC STATE ({static_duration}s)")
        print("="*60)

        for static_frame in range(static_frames):
            start_time = time.time()
            mujoco.mj_forward(model, data)
            viewer.sync()

            elapsed = time.time() - start_time
            if elapsed < frame_time:
                time.sleep(frame_time - elapsed)

            if static_frame == 0:
                print(f"  Static phase started at {time.strftime('%H:%M:%S')}")
            elif static_frame == static_frames - 1:
                print(f"  Static phase complete at {time.strftime('%H:%M:%S')}")

        # Phase 2: Deployment animation
        print("\n" + "="*60)
        print("PHASE 2: DEPLOYMENT ANIMATION")
        print("="*60)

        frame = 0
        last_print_frame = -100

        while viewer.is_running():
            start_time = time.time()

            cfg = configs[frame]

            # Set joint positions
            for i in range(config.ribs_count):
                data.qpos[hinge1_joints[i]] = cfg['hinge1'][i]
                data.qpos[hinge2_joints[i]] = cfg['hinge2'][i]
                data.qpos[hinge3_joints[i]] = cfg['hinge3'][i]

            mujoco.mj_forward(model, data)

            # Print coordinate system info at key frames
            if frame - last_print_frame >= 100:
                print(f"\n  Frame {frame}: {cfg['ratio']*100:.1f}% complete")
                print_coordinate_system_info(model, data, "hub")
                last_print_frame = frame

            viewer.sync()

            # Loop animation
            frame = (frame + 1) % len(configs)

            elapsed = time.time() - start_time
            if elapsed < frame_time:
                time.sleep(frame_time - elapsed)

    print("\nViewer closed.")


def main():
    """Main entry point for AstroMesh demo."""
    print("\n" + "="*60)
    print("PySpaceDyn AstroMesh Umbrella-Style Reflector Demo")
    print("="*60)
    print("Phase 1: Umbrella Truss Core Structure - 90% Complete")
    print("="*60)

    # Test 1: Model creation
    model, hinge1_joints, hinge2_joints, hinge3_joints = test_model_creation()

    if model is None:
        print("\n✗ Model creation failed. Exiting.")
        return

    # Test 2: Deployment animation
    print("\n" + "="*60)
    print("Run Deployment Animation?")
    print("="*60)
    print("This will launch a 3D viewer showing umbrella rib deployment.")
    print("Press Enter to continue or Ctrl+C to cancel...")

    try:
        input()
    except (EOFError, KeyboardInterrupt):
        print("\nSkipping animation demo.")
        return

    config = create_default_config()
    run_deployment_animation(config, model)

    print("\n" + "="*60)
    print("Demo Complete!")
    print("="*60)


if __name__ == '__main__':
    main()
