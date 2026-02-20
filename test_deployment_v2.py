"""Updated deployment animation with hub coordinate system visualization."""

import sys
sys.path.insert(0, '.')

import numpy as np
import time
import mujoco
import mujoco.viewer

from spacedyn.models.astromesh_config import AstroMeshConfig, UmbrellaRibConfig
from spacedyn.mujoco.umbrella_builder import create_umbrella_astromesh_model, set_stowed_state


def print_coordinate_system_info(model, data, body_name):
    """Print coordinate system information for a body.

    Args:
        model: MuJoCo model
        data: MuJoCo data
        body_name: Name of the body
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

    # Print axis endpoints for visualization reference
    scale = 0.15
    print(f"\nAxis endpoints (length = {scale:.2f}):")
    print(f"  X-axis end:  [{pos[0] + mat[0, 0]*scale:7.4f}, {pos[1] + mat[1, 0]*scale:7.4f}, {pos[2] + mat[2, 0]*scale:7.4f}]")
    print(f"  Y-axis end:  [{pos[0] + mat[0, 1]*scale:7.4f}, {pos[1] + mat[1, 1]*scale:7.4f}, {pos[2] + mat[2, 1]*scale:7.4f}]")
    print(f"  Z-axis end:  [{pos[0] + mat[0, 2]*scale:7.4f}, {pos[1] + mat[1, 2]*scale:7.4f}, {pos[2] + mat[2, 2]*scale:7.4f}]")
    print(f"{'='*50}")


def run_deployment_animation():
    """Run deployment animation with correct handling of all ribs."""
    print("=" * 60)
    print("AstroMesh Deployment Animation (Updated)")
    print("=" * 60)

    rib_config = UmbrellaRibConfig(
        link1_length=0.30,
        link2_length=0.30,
        link3_length=0.30,
        link_radius=0.015,
        link_mass=0.05,
        hinge1_angle_range=(0.0, 1.5),  # 0 = deployed, 1.5 = stowed (folded down)
        hinge2_angle_range=(0.0, 1.5),
        hinge3_angle_range=(0.0, 1.5)
    )

    config = AstroMeshConfig(
        ribs_count=6,
        rib_config=rib_config,
        hub_radius=0.06,
        hub_mass=0.2
    )

    model = create_umbrella_astromesh_model(config)

    # Set the coordinate system geom diameter to 0.03
    model.vis.scale.framewidth = 0.03

    data = mujoco.MjData(model)

    # Set initial state to stowed (folded down) - now at max angle (1.5)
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

    for i in range(6):
        hinge1_joints.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"rib_{i}_hinge1"))
        hinge2_joints.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"rib_{i}_hinge2"))
        hinge3_joints.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"rib_{i}_hinge3"))

    # Generate animation keyframes
    print("\nGenerating animation...")
    num_steps = 400  # Original speed
    extra_hold_steps = 1200  # Extra frames holding final state (20s at 60fps = 1200)
    configs = []

    for step in range(num_steps):
        ratio = step / (num_steps - 1)  # 0 = stowed, 1 = deployed

        config = {'hinge1': [], 'hinge2': [], 'hinge3': [], 'ratio': ratio}

        for i in range(6):
            # Get joint range for this rib
            j1_min, j1_max = model.jnt_range[hinge1_joints[i]]
            j2_min, j2_max = model.jnt_range[hinge2_joints[i]]
            j3_min, j3_max = model.jnt_range[hinge3_joints[i]]

            # Interpolate:
            # Hinge1 (+Y): max (stowed,向下) -> min (locked at 90°, horizontal)
            # Hinge2 (-Y): max (stowed) -> min (deployed) [opposite due to axis direction]
            # Hinge3 (+Y): max (stowed) -> min (deployed) [same as hinge1 axis]
            # All hinges start at max (set_stowed_state) and go to min
            angle1 = j1_max - ratio * (j1_max - j1_min)
            angle2 = j2_max - ratio * (j2_max - j2_min)
            angle3 = j3_max - ratio * (j3_max - j3_min)

            config['hinge1'].append(angle1)
            config['hinge2'].append(angle2)
            config['hinge3'].append(angle3)

        configs.append(config)

    # Add extra frames holding the final deployed state
    final_config = configs[-1]
    for _ in range(extra_hold_steps):
        configs.append(final_config)

    print("\nAnimation ready. Launching viewer...")
    print("\nNOTE: In the viewer, you can:")
    print("  - Press 'F' to cycle through frame displays (Body/Geom/Inertia)")
    print("  - The BODY frame display shows coordinate axes:")
    print("    * RED = X-axis, GREEN = Y-axis, BLUE = Z-axis")
    print("  - Watch the console for hub coordinate system updates")
    print("\nAnimation sequence:")
    print("  0-5s:     Static initial state (stowed)")
    print("  5-18s:    Deployment animation (original speed)")
    print("  18-38s:   Hold final deployed state (extended observation)")
    print("  38s+:     Loop back to deployed state")
    print("="*60)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Enable body frame visualization in the viewer
        viewer.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
        viewer.opt.label = mujoco.mjtLabel.mjLABEL_BODY

        viewer.sync()

        # Static phase: 5 seconds of initial state
        static_duration = 5.0  # seconds
        fps = 30
        static_frames = int(static_duration * fps)

        print("\n" + "="*60)
        print(f"STATIC PHASE: {static_duration}s pause to observe initial state")
        print("="*60)

        for static_frame in range(static_frames):
            start_time = time.time()

            # Keep joints in initial stowed state
            # (already set by set_stowed_state earlier)
            mujoco.mj_forward(model, data)
            viewer.sync()

            elapsed = time.time() - start_time
            if elapsed < 1.0 / fps:
                time.sleep(1.0 / fps - elapsed)

            # Print status at start and end of static phase
            if static_frame == 0:
                print(f"\nStatic phase started at {time.strftime('%H:%M:%S')}")
            elif static_frame == static_frames - 1:
                print(f"Static phase complete at {time.strftime('%H:%M:%S')}")
                print("\nStarting deployment animation...")

        # Animation phase
        frame = 0
        frame_time = 1.0 / fps
        last_print_frame = -100  # Initialize to ensure first print

        while viewer.is_running():
            start_time = time.time()

            cfg = configs[frame]

            for i in range(6):
                data.qpos[hinge1_joints[i]] = cfg['hinge1'][i]
                data.qpos[hinge2_joints[i]] = cfg['hinge2'][i]
                data.qpos[hinge3_joints[i]] = cfg['hinge3'][i]

            mujoco.mj_forward(model, data)

            # Print coordinate system info at key frames
            if frame - last_print_frame >= 100:
                print(f"\nFrame {frame}: {cfg['ratio']*100:.1f}% complete")
                print_coordinate_system_info(model, data, "hub")
                last_print_frame = frame

            viewer.sync()

            frame = (frame + 1) % len(configs)

            elapsed = time.time() - start_time
            if elapsed < frame_time:
                time.sleep(frame_time - elapsed)

    print("Viewer closed.")


if __name__ == "__main__":
    try:
        run_deployment_animation()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
