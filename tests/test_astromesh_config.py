"""Tests for AstroMesh configuration."""

import numpy as np
from spacedyn.models.astromesh_config import AstroMeshConfig, TrussSegmentConfig


def test_astromesh_config_defaults():
    """Test default configuration."""
    config = AstroMeshConfig()

    assert config.reflector_major_axis == 1.2
    assert config.reflector_minor_axis == 0.6
    assert config.truss_segments == 6
    assert config.truss_radius is not None
    assert config.truss_segment_length is not None


def test_astromesh_config_derived_params():
    """Test derived parameter calculation."""
    config = AstroMeshConfig()

    # Radius should be average of semi-axes
    expected_radius = (1.2 + 0.6) / 4.0
    assert np.isclose(config.truss_radius, expected_radius)

    # Segment length should be circumference / num_segments
    expected_length = (2 * np.pi * expected_radius) / 6
    assert np.isclose(config.truss_segment_length, expected_length)


def test_truss_segment_config_defaults():
    """Test default truss segment configuration."""
    config = TrussSegmentConfig(index=0, segment_length=0.5)

    assert config.index == 0
    assert config.segment_length == 0.5
    assert config.hinge_angle_range == (0.0, np.pi)


def test_truss_segment_config_custom():
    """Test custom truss segment configuration."""
    config = TrussSegmentConfig(
        index=1,
        segment_length=0.8,
        segment_mass=1.0,
        hinge_angle_range=(-np.pi/2, np.pi/2)
    )

    assert config.index == 1
    assert config.segment_length == 0.8
    assert config.segment_mass == 1.0
    assert config.hinge_angle_range == (-np.pi/2, np.pi/2)


if __name__ == '__main__':
    test_astromesh_config_defaults()
    test_astromesh_config_derived_params()
    test_truss_segment_config_defaults()
    test_truss_segment_config_custom()
    print("All tests passed!")
