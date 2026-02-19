"""Tests for AstroMesh truss models."""

import numpy as np
from spacedyn.models.astromesh_config import TrussSegmentConfig
from spacedyn.models.astromesh_truss import TrussSegment, AstroMeshTruss


def test_truss_segment_creation():
    """Test truss segment creation."""
    config = TrussSegmentConfig(index=0, segment_length=0.5)
    segment = TrussSegment(config)

    assert segment.index == 0
    assert segment.length == 0.5
    assert np.isclose(segment.hinge1_angle, 0.0)
    assert np.isclose(segment.hinge2_angle, 0.0)


def test_truss_segment_angle_set():
    """Test setting hinge angles."""
    config = TrussSegmentConfig(index=0, segment_length=0.5)
    segment = TrussSegment(config)

    segment.set_hinge_angles(np.pi/2, np.pi/2)

    assert np.isclose(segment.hinge1_angle, np.pi/2)
    assert np.isclose(segment.hinge2_angle, np.pi/2)


def test_truss_segment_angle_clamp():
    """Test angle clamping to valid range."""
    config = TrussSegmentConfig(index=0, segment_length=0.5)
    segment = TrussSegment(config)

    # Try to set angle beyond range
    segment.set_hinge_angles(2 * np.pi, -np.pi)

    # Should be clamped to [0, pi]
    assert np.isclose(segment.hinge1_angle, np.pi)
    assert np.isclose(segment.hinge2_angle, 0.0)


def test_truss_segment_deployment_ratio():
    """Test deployment ratio calculation."""
    config = TrussSegmentConfig(index=0, segment_length=0.5)
    segment = TrussSegment(config)

    # Initially stowed (0 ratio)
    assert np.isclose(segment.get_deployment_ratio(), 0.0)

    # Half deployed (0.5 ratio)
    segment.set_hinge_angles(np.pi/2, np.pi/2)
    assert np.isclose(segment.get_deployment_ratio(), 0.5)

    # Fully deployed (1.0 ratio)
    segment.set_hinge_angles(np.pi, np.pi)
    assert np.isclose(segment.get_deployment_ratio(), 1.0)


def test_truss_segment_is_deployed():
    """Test deployment state detection."""
    config = TrussSegmentConfig(index=0, segment_length=0.5)
    segment = TrussSegment(config)

    # Initially stowed
    assert segment.is_fully_stowed()
    assert not segment.is_fully_deployed()

    # Half deployed
    segment.set_hinge_angles(np.pi/2, np.pi/2)
    assert not segment.is_fully_stowed()
    assert not segment.is_fully_deployed()

    # Fully deployed
    segment.set_hinge_angles(np.pi, np.pi)
    assert not segment.is_fully_stowed()
    assert segment.is_fully_deployed()


def test_astromesh_truss_creation():
    """Test AstroMesh truss ring creation."""
    configs = [
        TrussSegmentConfig(index=i, segment_length=0.5)
        for i in range(6)
    ]
    segments = [TrussSegment(cfg) for cfg in configs]
    truss = AstroMeshTruss(segments, radius=0.5)

    assert truss.num_segments == 6
    assert np.isclose(truss.radius, 0.5)


def test_astromesh_truss_deployment():
    """Test overall truss deployment."""
    configs = [
        TrussSegmentConfig(index=i, segment_length=0.5)
        for i in range(6)
    ]
    segments = [TrussSegment(cfg) for cfg in configs]
    truss = AstroMeshTruss(segments, radius=0.5)

    # Initially stowed
    assert truss.is_fully_stowed()
    assert np.isclose(truss.get_overall_deployment_ratio(), 0.0)

    # Set all segments to half deployed
    truss.set_all_hinge_angles(np.pi/2)
    assert not truss.is_fully_stowed()
    assert not truss.is_fully_deployed()
    assert np.isclose(truss.get_overall_deployment_ratio(), 0.5)

    # Fully deploy
    truss.set_all_hinge_angles(np.pi)
    assert truss.is_fully_deployed()
    assert np.isclose(truss.get_overall_deployment_ratio(), 1.0)


def test_astromesh_truss_segment_angles():
    """Test segment angle calculation."""
    configs = [
        TrussSegmentConfig(index=i, segment_length=0.5)
        for i in range(4)
    ]
    segments = [TrussSegment(cfg) for cfg in configs]
    truss = AstroMeshTruss(segments, radius=0.5)

    angles = truss.get_segment_angles()
    assert len(angles) == 4

    # Check 4 segments are evenly spaced
    expected = np.array([0, np.pi/2, np.pi, 3*np.pi/2])
    assert np.allclose(angles, expected)


def test_truss_segment_min_segments():
    """Test minimum segments requirement."""
    configs = [
        TrussSegmentConfig(index=i, segment_length=0.5)
        for i in range(2)  # Only 2 segments
    ]
    segments = [TrussSegment(cfg) for cfg in configs]

    try:
        truss = AstroMeshTruss(segments, radius=0.5)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "at least 3 segments" in str(e)


if __name__ == '__main__':
    test_truss_segment_creation()
    test_truss_segment_angle_set()
    test_truss_segment_angle_clamp()
    test_truss_segment_deployment_ratio()
    test_truss_segment_is_deployed()
    test_astromesh_truss_creation()
    test_astromesh_truss_deployment()
    test_astromesh_truss_segment_angles()
    test_truss_segment_min_segments()
    print("All tests passed!")
