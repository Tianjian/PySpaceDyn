"""Phase 4 Demo: Rib-end 2 DOF Joints

This script demonstrates the 2 DOF joints attached to the rib-end,
which control the orientation of the AstroMesh reflector.

Key Features:
- Joint Y (Pitch): Rotates around Y axis, range [-90°, +90°]
- Joint Z (Yaw): Rotates around Z axis, range [-180°, 180°]
- Animated joint control to demonstrate pointing capability
- 40-second smooth animation with continuous viewer updates
"""

import numpy as np
from spacedyn.models.astromesh_config import AstroMeshConfig, UmbrellaRibConfig
from spacedyn.mujoco.umbrella_builder import UmbrellaAstroMeshBuilder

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
    print("Phase 4 Demo: Rib-end 2 DOF Joints")
    print("=" * 70)
    print()
    print("This demo shows:")
    print("  1. Rib-end 2 DOF joints (Pitch and Yaw)")
    print("  2. Animated joint control")
    print("  3. AstroMesh orientation adjustment")
    print()

    # Create config with rib joints enabled
    rib_config = UmbrellaRibConfig(
        link1_length=0.3,
        link2_length=0.3,
        link3_length=0.3,
        # link_radius uses default (0.0025m = 0.25cm)
        # link_mass uses default (0.1kg)
    )

    config = AstroMeshConfig(
        rib_config=rib_config,
        ribs_count=6,
        # hub_radius uses default (0.02m = 2cm)
        # hub_mass uses default (0.2kg)

        # Enable rib-end 2 DOF joints
        rib_joint_enabled=True,
        rib_joint_y_range=(-np.pi/2, np.pi/2),  # [-90°, +90°]
        rib_joint_z_range=(-np.pi, np.pi),        # [-180°, 180°]

        # Joint physical properties
        rib_joint_stiffness=10.0,
        rib_joint_damping=20.0,
    )

    print("Configuration:")
    print(f"  Ribs count: {config.ribs_count}")
    print(f"  Rib joints enabled: {config.rib_joint_enabled}")
    print(f"  Joint Y range: [{np.degrees(config.rib_joint_y_range[0]):.1f}°, {np.degrees(config.rib_joint_y_range[1]):.1f}°]")
    print(f"  Joint Z range: [{np.degrees(config.rib_joint_z_range[0]):.1f}°, {np.degrees(config.rib_joint_z_range[1]):.1f}°]")
    print()

    # Build model
    print("Building MuJoCo model...")
    builder = UmbrellaAstroMeshBuilder(config)
    model = builder.build()
    print(f"  ✓ Model created successfully")
    print(f"  Bodies: {model.nbody}")
    print(f"  Joints: {model.njnt}")
    print()

    # Find joint IDs
    joint_y_id = None
    joint_z_id = None
    for i in range(model.njnt):
        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        if joint_name == 'rib_joint_Y':
            joint_y_id = i
        if joint_name == 'rib_joint_Z':
            joint_z_id = i

    if joint_y_id is None or joint_z_id is None:
        print("ERROR: Rib joints not found in model")
        return

    print(f"  rib_joint_Y ID: {joint_y_id}")
    print(f"  rib_joint_Z ID: {joint_z_id}")
    print()

    # Deploy ribs to fully deployed state
    print("Deploying ribs...")
    data = mujoco.MjData(model)

    # Set all rib hinges to min angle (deployed)
    for i in range(model.njnt):
        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        if joint_name and ('hinge' in joint_name):
            data.qpos[i] = model.jnt_range[i, 0]  # Min angle = deployed

    mujoco.mj_forward(model, data)
    print("  ✓ Ribs deployed")
    print()

    # Animation parameters
    sim_duration = 40.0  # seconds (increased for better visibility)
    print("Starting animation...")
    print("  Joint Y (Pitch) will oscillate: -30° → +30° → -30°")
    print("  Joint Z (Yaw) will oscillate: -60° → +60° → -60°")
    print(f"  Animation duration: {sim_duration} seconds")
    print()

    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Simulation parameters
        dt = model.opt.timestep
        steps = int(sim_duration / dt)

        # Animation phases
        phase_duration = sim_duration / 4  # 4 phases
        current_time = 0.0

        for step in range(steps):
            # Calculate joint angles based on time
            if current_time < phase_duration:
                # Phase 1: Pitch from 0 to +30°, Yaw from 0 to +60° (slower movement)
                t = current_time / phase_duration
                pitch_y = np.pi/6 * np.sin(t * np.pi / 2)  # 0 to 30°
                yaw_z = np.pi/3 * np.sin(t * np.pi / 2)    # 0 to 60°
            elif current_time < 2 * phase_duration:
                # Phase 2: Pitch from +30° to -30°, Yaw from +60° to -60°
                t = (current_time - phase_duration) / phase_duration
                pitch_y = np.pi/6 * np.cos(t * np.pi)  # 30° to -30°
                yaw_z = np.pi/3 * np.cos(t * np.pi)    # 60° to -60°
            elif current_time < 3 * phase_duration:
                # Phase 3: Pitch from -30° to 0, Yaw from -60° to 0
                t = (current_time - 2 * phase_duration) / phase_duration
                pitch_y = -np.pi/6 * np.sin(t * np.pi / 2)  # -30° to 0
                yaw_z = -np.pi/3 * np.sin(t * np.pi / 2)    # -60° to 0
            else:
                # Phase 4: Hold at 0
                pitch_y = 0
                yaw_z = 0

            # Set joint angles
            data.qpos[joint_y_id] = pitch_y
            data.qpos[joint_z_id] = yaw_z

            # Step simulation
            mujoco.mj_step(model, data)

            # Update viewer every frame for smooth animation
            viewer.sync()

            # Print status every 2 seconds
            if step % int(2.0 / dt) == 0:
                print(f"  Time: {current_time:.1f}s | "
                      f"Pitch: {np.degrees(pitch_y):.1f}° | "
                      f"Yaw: {np.degrees(yaw_z):.1f}°")

            current_time += dt

        print("\n✓ Animation completed")
        print()
        print("Phase 4 Demo finished successfully!")
        print()
        print("Summary:")
        print("  ✓ Rib-end 2 DOF joints implemented")
        print("  ✓ Joint Y (Pitch) controls vertical orientation")
        print("  ✓ Joint Z (Yaw) controls horizontal orientation")
        print("  ✓ Joints can be controlled independently")
        print()


if __name__ == "__main__":
    main()
