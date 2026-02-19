"""Unit tests for UmbrellaRib."""

import pytest
import numpy as np
from spacedyn.models.umbrella_rib import UmbrellaRib
from spacedyn.models.astromesh_config import UmbrellaRibConfig


def test_umbrella_rib_config_defaults():
    """Test UmbrellaRibConfig default values."""
    config = UmbrellaRibConfig()
    assert config.link1_length == 0.25
    assert config.link2_length == 0.25
    assert config.link3_length == 0.25
    assert config.hinge1_angle_range == (0.0, 2.5)
    assert config.hinge2_angle_range == (0.0, 2.5)
    assert config.lock_joint_type == "high_damping"
    assert config.lock_joint_damping == 500.0


def test_umbrella_rib_config_validation():
    """Test UmbrellaRibConfig validation."""
    # Valid config
    config = UmbrellaRibConfig(
        link1_length=0.3,
        link2_length=0.3,
        link3_length=0.3,
    )
    assert config is not None

    # Invalid: negative length
    with pytest.raises(ValueError):
        UmbrellaRibConfig(link1_length=-0.1)

    # Invalid: wrong lock type
    with pytest.raises(ValueError):
        UmbrellaRibConfig(lock_joint_type="invalid")

    # Invalid: invalid angle range
    with pytest.raises(ValueError):
        UmbrellaRibConfig(hinge1_angle_range=(1.0, 0.5))


def test_umbrella_rib_initialization():
    """Test UmbrellaRib initialization."""
    config = UmbrellaRibConfig()
    rib = UmbrellaRib(config, index=0)

    assert rib.index == 0
    assert rib.hinge1_angle == 0.0
    assert rib.hinge2_angle == 0.0
    assert rib.get_deployment_ratio() == 0.0


def test_umbrella_rib_hinge_angles():
    """Test hinge angle getting and setting."""
    config = UmbrellaRibConfig()
    rib = UmbrellaRib(config, index=0)

    # Initial state
    assert rib.get_hinge_angles() == (0.0, 0.0)

    # Set angles
    rib.set_hinge_angles(1.25, 1.25)
    assert rib.get_hinge_angles() == (1.25, 1.25)

    # Test clipping to range
    rib.set_hinge_angles(5.0, -1.0)  # Out of range
    h1, h2 = rib.get_hinge_angles()
    assert h1 == 2.5  # Clipped to max
    assert h2 == 0.0  # Clipped to min


def test_umbrella_rib_deployment_ratio():
    """Test deployment ratio calculation."""
    config = UmbrellaRibConfig()
    rib = UmbrellaRib(config, index=0)

    # Stowed state
    assert rib.get_deployment_ratio() == 0.0

    # Half deployed
    rib.set_hinge_angles(1.25, 1.25)
    assert rib.get_deployment_ratio() == 0.5

    # Fully deployed
    rib.set_hinge_angles(2.5, 2.5)
    assert rib.get_deployment_ratio() == 1.0


def test_umbrella_rib_fully_deployed():
    """Test fully deployed check."""
    config = UmbrellaRibConfig()
    rib = UmbrellaRib(config, index=0)

    # Stowed
    assert not rib.is_fully_deployed()

    # Fully deployed
    rib.set_hinge_angles(2.5, 2.5)
    assert rib.is_fully_deployed()

    # Near fully deployed (within tolerance)
    rib.set_hinge_angles(2.49, 2.5)
    assert rib.is_fully_deployed(tolerance=0.02)


def test_umbrella_rib_fully_stowed():
    """Test fully stowed check."""
    config = UmbrellaRibConfig()
    rib = UmbrellaRib(config, index=0)

    # Stowed
    assert rib.is_fully_stowed()

    # Deployed
    rib.set_hinge_angles(1.0, 1.0)
    assert not rib.is_fully_stowed()


def test_umbrella_rib_anchor_position():
    """Test anchor position calculation."""
    config = UmbrellaRibConfig()
    rib = UmbrellaRib(config, index=0)

    # Stowed state: all angles at 0
    x, y, z = rib.get_anchor_position(angle_offset=0.0)
    assert x == pytest.approx(0.75, abs=0.01)  # 0.25 + 0.25 + 0.25
    assert y == 0.0
    assert z == 0.0

    # Half deployed
    rib.set_hinge_angles(1.25, 1.25)
    x, y, z = rib.get_anchor_position(angle_offset=0.0)
    # Should be somewhere between 0 and 0.75
    assert 0.0 < x < 0.75
    assert y > 0.0  # Should have Y component when deployed

    # Full deployment at different angle offsets
    rib.set_hinge_angles(2.5, 2.5)

    # Angle offset = 0 (pointing along +X)
    x0, y0, z0 = rib.get_anchor_position(angle_offset=0.0)
    assert y0 == pytest.approx(0.0, abs=0.001)

    # Angle offset = pi/2 (pointing along +Y)
    x90, y90, z90 = rib.get_anchor_position(angle_offset=np.pi/2)
    assert x90 == pytest.approx(0.0, abs=0.001)
    assert y90 > 0.0


def test_umbrella_rib_link_masses():
    """Test link mass calculation."""
    config = UmbrellaRibConfig(link_mass=0.15)
    rib = UmbrellaRib(config, index=0)

    m1, m2, m3 = rib.get_link_masses()
    assert m1 == 0.15
    assert m2 == 0.15
    assert m3 == 0.15


def test_umbrella_rib_total_length():
    """Test total length calculation."""
    config = UmbrellaRibConfig(
        link1_length=0.3,
        link2_length=0.25,
        link3_length=0.2
    )
    rib = UmbrellaRib(config, index=0)

    assert rib.get_total_length() == 0.75


def test_umbrella_rib_repr():
    """Test string representation."""
    config = UmbrellaRibConfig()
    rib = UmbrellaRib(config, index=3)

    repr_str = repr(rib)
    assert "UmbrellaRib" in repr_str
    assert "index=3" in repr_str
    assert "deployment=0%" in repr_str

    rib.set_hinge_angles(1.25, 1.25)
    repr_str = repr(rib)
    assert "deployment=50%" in repr_str


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
