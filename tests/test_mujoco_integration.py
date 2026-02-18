"""Tests for MuJoCo integration with solar array satellites."""

import pytest
import numpy as np
from unittest.mock import Mock, MagicMock, patch

from spacedyn.models.solar_array_satellite import (
    SolarWingConfig,
    ManipulatorConfig,
    SolarArraySatellite,
    create_simple_solar_satellite,
)
from spacedyn.models.parameters import LinkParameters, ModelParameters


class TestSolarArrayMuJoCoBuilder:
    """Test SolarArrayMuJoCoBuilder."""

    def test_init_with_solar_wings(self):
        """Test initialization with solar wings."""
        # Create satellite with wings
        satellite = create_simple_solar_satellite(
            body_mass=100.0, has_left_wing=True, has_right_wing=True
        )

        params = satellite.to_model_parameters()

        # Mock MuJoCo availability check
        with patch('spacedyn.mujoco.solar_array_builder.MUJOCO_AVAILABLE', True):
            from spacedyn.mujoco.solar_array_builder import SolarArrayMuJoCoBuilder
            builder = SolarArrayMuJoCoBuilder(params)

            assert len(builder.satellite_config) == 2
            assert builder.manipulator_config is None

    def test_build_xml_without_mujoco(self):
        """Test that XML can be built even without MuJoCo installed."""
        satellite = create_simple_solar_satellite(
            body_mass=100.0, has_left_wing=True, has_right_wing=True
        )
        params = satellite.to_model_parameters()

        from spacedyn.mujoco.solar_array_builder import SolarArrayMuJoCoBuilder

        # Can build XML string without MuJoCo
        builder = SolarArrayMuJoCoBuilder(params)
        xml_str = builder._build_xml()

        # XML should contain expected elements
        assert '<?xml version="1.0"' in xml_str
        assert '<mujoco>' in xml_str
        assert 'solar_wing' in xml_str
        assert '<actuator>' in xml_str
        assert '</mujoco>' in xml_str


class TestOrbitalRobotSimulator:
    """Test OrbitalRobotSimulator."""

    def test_init_without_mujoco(self):
        """Test initialization requires MuJoCo."""
        with patch('spacedyn.mujoco.solar_array_builder.MUJOCO_AVAILABLE', False):
            from spacedyn.mujoco.solar_array_builder import OrbitalRobotSimulator

            with pytest.raises(ImportError):
                OrbitalRobotSimulator(None, None)

    @patch('spacedyn.mujoco.solar_array_builder.MUJOCO_AVAILABLE', True)
    def test_init_with_satellite(self):
        """Test initialization with satellite model."""
        # Create mock MuJoCo objects
        mock_model = Mock()
        mock_model.joint_names = ['joint_0', 'joint_1']
        mock_data = Mock()
        mock_data.qpos = np.array([0.0] * 10)
        mock_data.qvel = np.array([0.0] * 10)
        mock_data.time = 0.0
        mock_data.ctrl = np.array([0.0] * 5)

        # Create satellite
        satellite = create_simple_solar_satellite(
            body_mass=100.0, has_left_wing=True, has_right_wing=True
        )

        from spacedyn.mujoco.solar_array_builder import OrbitalRobotSimulator

        with patch('spacedyn.mujoco.simulator.MujocoSimulator') as MockSim:
            mock_sim = Mock()
            MockSim.return_value = mock_sim

            sim = OrbitalRobotSimulator(mock_model, mock_data, satellite=satellite)

            assert sim.satellite == satellite
            assert sim.time == 0.0
            assert 'left' in sim.wing_states
            assert 'right' in sim.wing_states

    @patch('spacedyn.mujoco.solar_array_builder.MUJOCO_AVAILABLE', True)
    def test_power_generation(self):
        """Test power generation computation."""
        # Create mock MuJoCo objects
        mock_model = Mock()
        mock_model.joint_names = ['joint_0']
        mock_data = Mock()
        mock_data.qpos = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])  # Identity quaternion
        mock_data.qvel = np.array([0.0] * 10)
        mock_data.time = 0.0
        mock_data.ctrl = np.array([0.0] * 5)

        # Create satellite with wings
        satellite = create_simple_solar_satellite(
            body_mass=100.0, has_left_wing=True, has_right_wing=True
        )

        from spacedyn.mujoco.solar_array_builder import OrbitalRobotSimulator

        with patch('spacedyn.mujoco.simulator.MujocoSimulator') as MockSim:
            mock_sim = Mock()
            MockSim.return_value = mock_sim

            sim = OrbitalRobotSimulator(mock_model, mock_data, satellite=satellite)

            # Set wing angles to deployed state (90 degrees = pi/2)
            for wing_state in sim.wing_states.values():
                wing_state['angle'] = np.pi / 2

            # Get power (sun from front, wings deployed 90 degrees)
            power = sim.get_power_generation()
            assert power > 0  # Should generate power

    @patch('spacedyn.mujoco.solar_array_builder.MUJOCO_AVAILABLE', True)
    def test_orbital_dynamics_update(self):
        """Test orbital dynamics update."""
        mock_model = Mock()
        mock_data = Mock()
        mock_data.qpos = np.array([0.0] * 10)
        mock_data.qvel = np.array([0.0] * 10)
        mock_data.time = 0.0
        mock_data.ctrl = np.array([0.0] * 5)

        satellite = create_simple_solar_satellite(body_mass=100.0)

        from spacedyn.mujoco.solar_array_builder import OrbitalRobotSimulator

        with patch('spacedyn.mujoco.simulator.MujocoSimulator') as MockSim:
            mock_sim = Mock()
            MockSim.return_value = mock_sim

            sim = OrbitalRobotSimulator(mock_model, mock_data, satellite=satellite)

            # Initial state
            initial_r = sim.orbital_state[:3].copy()

            # Step
            sim._update_orbital_dynamics(1.0)

            # Position should change
            new_r = sim.orbital_state[:3]
            assert not np.allclose(initial_r, new_r)

    @patch('spacedyn.mujoco.solar_array_builder.MUJOCO_AVAILABLE', True)
    def test_environmental_torques(self):
        """Test environmental torque computation."""
        mock_model = Mock()
        mock_data = Mock()
        mock_data.qpos = np.array([0.0] * 10)
        mock_data.qvel = np.array([0.0] * 10)
        mock_data.time = 0.0
        mock_data.ctrl = np.array([0.0] * 5)

        satellite = create_simple_solar_satellite(
            body_mass=100.0, has_left_wing=True, has_right_wing=True
        )

        from spacedyn.mujoco.solar_array_builder import OrbitalRobotSimulator

        with patch('spacedyn.mujoco.simulator.MujocoSimulator') as MockSim:
            mock_sim = Mock()
            MockSim.return_value = mock_sim

            sim = OrbitalRobotSimulator(mock_model, mock_data, satellite=satellite)

            # Compute environmental torques
            torque = sim._compute_environmental_torques()

            # Should have both gravity gradient and SRP components
            assert torque.shape == (3,)


class TestCreateMujocoModel:
    """Test create_mujoco_model_from_satellite function."""

    def test_without_mujoco(self):
        """Test that MuJoCo is required."""
        satellite = create_simple_solar_satellite(body_mass=100.0)

        with patch('spacedyn.mujoco.solar_array_builder.MUJOCO_AVAILABLE', False):
            from spacedyn.mujoco.solar_array_builder import create_mujoco_model_from_satellite

            with pytest.raises(ImportError):
                create_mujoco_model_from_satellite(satellite)

    @patch('spacedyn.mujoco.solar_array_builder.MUJOCO_AVAILABLE', True)
    def test_with_satellite(self):
        """Test model creation with satellite."""
        satellite = create_simple_solar_satellite(
            body_mass=100.0, has_left_wing=True, has_right_wing=True
        )

        from spacedyn.mujoco.solar_array_builder import (
            create_mujoco_model_from_satellite,
            SolarArrayMuJoCoBuilder
        )

        with patch('spacedyn.mujoco.solar_array_builder.SolarArrayMuJoCoBuilder') as MockBuilder:
            mock_builder = Mock()
            mock_model = Mock()
            mock_builder.build.return_value = mock_model
            MockBuilder.return_value = mock_builder

            with patch('spacedyn.mujoco.solar_array_builder.mujoco') as mock_mujoco:
                mock_data = Mock()
                mock_mujoco.MjData.return_value = mock_data

                model, data = create_mujoco_model_from_satellite(satellite, verbose=False)

                assert model == mock_model
                assert data == mock_data
                MockBuilder.assert_called_once()


class TestIntegrationScenarios:
    """Test integration scenarios."""

    @patch('spacedyn.mujoco.solar_array_builder.MUJOCO_AVAILABLE', True)
    def test_simple_satellite_workflow(self):
        """Test simple satellite creation workflow."""
        # Create satellite
        satellite = create_simple_solar_satellite(
            body_mass=100.0, has_left_wing=True, has_right_wing=False
        )

        # Verify configuration
        assert satellite.left_wing is not None
        assert satellite.right_wing is None
        assert satellite.total_mass > 100

        # Convert to ModelParameters
        params = satellite.to_model_parameters()
        assert len(params.solar_wings) == 1
        assert params.solar_wings[0].axis == 'left'

    @patch('spacedyn.mujoco.solar_array_builder.MUJOCO_AVAILABLE', True)
    def test_space_robot_workflow(self):
        """Test space robot creation workflow."""
        from spacedyn.models.solar_array_satellite import create_space_robot_with_solar_wings

        satellite = create_space_robot_with_solar_wings(body_mass=100.0)

        # Verify configuration
        assert satellite.left_wing is not None
        assert satellite.right_wing is not None
        assert satellite.manipulator is not None
        assert satellite.manipulator.num_joints == 7
        # Body (100) + wings (2 * 2 panels * 2m * 1m * ~3kg/m²) + arm (~22kg)
        # New smaller wings: 100 + 24 + 22 ≈ 146 kg
        assert satellite.total_mass > 140  # Body + wings + arm

        # Convert to ModelParameters
        params = satellite.to_model_parameters()
        assert len(params.solar_wings) == 2
        assert params.manipulator_config is not None
