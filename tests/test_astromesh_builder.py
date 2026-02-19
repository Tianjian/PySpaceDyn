"""Tests for AstroMesh MuJoCo builder."""

import numpy as np
from spacedyn.models.astromesh_config import AstroMeshConfig
from spacedyn.mujoco.astromesh_builder import AstroMeshBuilder, create_astromesh_model


def test_builder_creation():
    """Test builder creation."""
    config = AstroMeshConfig()
    builder = AstroMeshBuilder(config)

    assert builder.config == config
    assert len(builder.xml_parts) == 0


def test_xml_structure():
    """Test XML structure generation."""
    config = AstroMeshConfig()
    builder = AstroMeshBuilder(config)

    xml_str = builder._build_xml()

    # Check for required XML elements
    assert '<?xml version="1.0" ?>' in xml_str
    assert '<mujoco>' in xml_str
    assert '</mujoco>' in xml_str
    assert '<compiler' in xml_str
    assert '<option>' in xml_str
    assert '<asset>' in xml_str
    assert '</asset>' in xml_str
    assert '<worldbody>' in xml_str
    assert '</worldbody>' in xml_str


def test_model_creation():
    """Test MuJoCo model creation."""
    config = AstroMeshConfig()

    try:
        model = create_astromesh_model(config)

        # Check model properties
        assert model is not None
        assert model.nbody > 0
        assert model.njnt > 0
        assert model.ngeom > 0

        # Check for expected bodies
        body_names = []
        for i in range(model.nbody):
            body_name = model.names[model.name_bodyadr[i]:].split(b'\x00')[0].decode('utf-8')
            body_names.append(body_name)

        assert 'hub' in body_names
        assert 'reflector_mesh_body' in body_names

        # Check for truss segments (simple naming: segment_N)
        segment_bodies = [name for name in body_names if 'segment_' in name and '_inner' not in name and '_outer' not in name and '_cross' not in name]
        # Should have 1 body per segment for Phase 1
        assert len(segment_bodies) == config.truss_segments

        # Verify we have all expected segments
        for i in range(config.truss_segments):
            assert f'segment_{i}' in body_names

    except ImportError:
        print("Warning: MuJoCo not available, skipping test")


def test_truss_joints():
    """Test truss hinge joints."""
    config = AstroMeshConfig()

    try:
        model = create_astromesh_model(config)

        # Find truss hinge joints (simple naming: segment_N_joint)
        truss_hinge_indices = []
        for i in range(model.njnt):
            joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
            if 'segment_' in joint_name and '_joint' in joint_name:
                truss_hinge_indices.append(i)

        # Should have one hinge per segment
        assert len(truss_hinge_indices) == config.truss_segments

        # Check joint limits
        for joint_idx in truss_hinge_indices:
            assert model.jnt_limited[joint_idx]
            jnt_range = model.jnt_range[joint_idx]
            assert np.isclose(jnt_range[0], 0.0, atol=0.01)
            assert np.isclose(jnt_range[1], np.pi, atol=0.01)

    except ImportError:
        print("Warning: MuJoCo not available, skipping test")


def test_reflector_mesh():
    """Test reflector mesh creation."""
    config = AstroMeshConfig()

    try:
        model = create_astromesh_model(config)

        # Check for reflector mesh
        mesh_names = []
        for i in range(model.ngeom):
            geom_name = model.names[model.name_geomadr[i]:].split(b'\x00')[0].decode('utf-8')
            mesh_names.append(geom_name)

        assert 'reflector_mesh_geom' in mesh_names

    except ImportError:
        print("Warning: MuJoCo not available, skipping test")


if __name__ == '__main__':
    test_builder_creation()
    test_xml_structure()
    test_model_creation()
    test_truss_joints()
    test_reflector_mesh()
    print("All tests passed!")
