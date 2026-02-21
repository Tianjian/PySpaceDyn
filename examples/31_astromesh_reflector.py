"""AstroMesh with reflector mesh demo."""

import numpy as np
try:
    import mujoco
    import mujoco.viewer
    MUJOCO_AVAILABLE = True
except ImportError:
    MUJOCO_AVAILABLE = False

from spacedyn.models.astromesh_config import AstroMeshConfig, UmbrellaRibConfig
from spacedyn.mujoco.umbrella_builder import UmbrellaAstroMeshBuilder


def create_default_config():
    """Create default AstroMesh configuration."""
    rib_config = UmbrellaRibConfig(
        link1_length=0.30,
        link2_length=0.30,
        link3_length=0.30,
        # link_radius uses AstroMeshConfig default (0.0025m = 0.25cm)
        # link_mass uses AstroMeshConfig default (0.1kg)
    )

    config = AstroMeshConfig(
        ribs_count=6,
        rib_config=rib_config,
        # hub_radius uses default from AstroMeshConfig (0.02m = 2cm)
        # hub_mass uses default from AstroMeshConfig (0.2kg)
        # mesh_rgba will use default golden color from AstroMeshConfig
    )

    return config


def print_config_info(config: AstroMeshConfig):
    """Print configuration information."""
    print("\n" + "="*60)
    print("AstroMesh Configuration")
    print("="*60)

    rib_config = config.rib_config
    print(f"\nRib Configuration:")
    print(f"  Link lengths: {rib_config.link1_length:.3f}m + {rib_config.link2_length:.3f}m + {rib_config.link3_length:.3f}m")
    print(f"  Link radius: {rib_config.link_radius*1000:.1f} mm")
    print(f"  Link mass: {rib_config.link_mass:.3f} kg (per link)")
    total_length = rib_config.link1_length + rib_config.link2_length + rib_config.link3_length
    print(f"  Total rib length: {total_length:.3f} m")

    print(f"\nReflector Mesh:")
    print(f"  RGBA: {config.mesh_rgba}")
    print(f"  Opacity: {config.mesh_rgba[3]}")

    print("\n" + "="*60)


def test_model_creation():
    """Test model creation with reflector mesh."""
    print("\n" + "="*60)
    print("Testing Model Creation with Reflector Mesh")
    print("="*60)

    config = create_default_config()
    builder = UmbrellaAstroMeshBuilder(config)

    model = builder.build()

    print(f"\n✓ Model created successfully")
    print(f"  Bodies: {model.nbody}")
    print(f"  Geoms: {model.ngeom}")
    print(f"  Meshes: {model.nmesh}")
    print(f"  Joints: {model.njnt}")

    # Check for reflector geom
    has_reflector = False
    for i in range(model.ngeom):
        geom_name = model.geom(i).name
        if 'reflector' in geom_name.lower():
            has_reflector = True
            print(f"\n  ✓ Found reflector geom: {geom_name}")
            geom = model.geom(i)
            print(f"    Type: {geom.type}")
            print(f"    RGBA: {geom.rgba}")
            break

    if not has_reflector:
        print(f"\n  ✗ Reflector geom not found")

    # Check hinge joints
    hinge_count = 0
    for i in range(model.njnt):
        jnt_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        if 'hinge' in jnt_name.lower():
            hinge_count += 1

    print(f"\n  Hinge joints: {hinge_count}")

    return model


def run_reflector_demo(model):
    """Run demo showing reflector mesh."""
    if not MUJOCO_AVAILABLE:
        print("\n✗ MuJoCo viewer not available")
        return

    print("\n" + "="*60)
    print("Running Reflector Demo")
    print("="*60)

    # Initialize simulation
    data = mujoco.MjData(model)

    # Set to stowed state
    for i in range(model.njnt):
        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        if 'hinge' in joint_name:
            data.qpos[i] = model.jnt_range[i, 1]  # Max angle (stowed)

    # Start viewer
    with mujoco.viewer.launch_passive(model, data) as viewer:
        print("\nViewer started. Press Ctrl+C to exit.")
        print("\nNote: Reflector mesh should be visible as a semi-transparent surface.")

        # Main loop
        step = 0
        deployed = False

        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            step += 1

            if step % 100 == 0:
                print(f"Step {step}")


def main():
    """Main function."""
    print("\n" + "="*60)
    print("AstroMesh Reflector Mesh Demo")
    print("="*60)

    # Create config and print info
    config = create_default_config()
    print_config_info(config)

    # Test model creation
    model = test_model_creation()

    # Run demo if MuJoCo available
    if MUJOCO_AVAILABLE:
        run_reflector_demo(model)
    else:
        print("\nInstall MuJoCo to run the viewer demo:")
        print("  pip install mujoco")


if __name__ == "__main__":
    main()
