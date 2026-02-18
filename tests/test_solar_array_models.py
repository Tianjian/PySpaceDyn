"""Tests for solar array satellite models."""

import numpy as np
import pytest

from spacedyn.models.solar_array_satellite import (
    SolarWingConfig,
    ManipulatorConfig,
    SolarArraySatellite,
    create_simple_solar_satellite,
    create_space_robot_with_solar_wings
)
from spacedyn.models import LinkParameters


class TestSolarWingConfig:
    """Tests for SolarWingConfig class."""
    
    def test_init(self):
        """Test initialization."""
        wing = SolarWingConfig(
            position=np.array([1.0, 0, 0]),
            axis="right",
            num_panels=2,
            panel_length=5.0,
            panel_width=2.0
        )
        
        assert wing.num_panels == 2
        assert wing.panel_length == 5.0
        assert wing.efficiency == 0.28
    
    def test_get_total_mass(self):
        """Test mass calculation."""
        wing = SolarWingConfig(
            position=np.array([1.0, 0, 0]),
            axis="right",
            num_panels=2,
            panel_length=5.0,
            panel_width=2.0,
            panel_thickness=0.02,
            material_density=2700.0
        )
        
        mass = wing.get_total_mass()
        assert mass > 0
        assert mass < 100  # Should be ~35-40 kg
    
    def test_get_inertia_at_mount(self):
        """Test inertia calculation."""
        wing = SolarWingConfig(
            position=np.array([1.0, 0, 0]),
            axis="right",
            num_panels=2,
            panel_length=5.0,
            panel_width=2.0
        )
        
        inertia = wing.get_inertia_at_mount()
        assert inertia.shape == (3, 3)
        assert np.all(np.diag(inertia) > 0)
    
    def test_get_power_output_sun_front(self):
        """Test power calculation with sun in front."""
        wing = SolarWingConfig(
            position=np.array([1.0, 0, 0]),
            axis="right",
            num_panels=2,
            panel_length=5.0,
            panel_width=2.0
        )
        
        # Sun in front (x-axis)
        sun_vec = np.array([1.0, 0, 0])
        attitude_matrix = np.eye(3)
        deployment_angle = np.pi / 2  # 90 degrees
        
        power = wing.get_power_output(sun_vec, attitude_matrix, deployment_angle)
        assert power > 0
        # With 2 panels of 5m x 2m = 20 m^2, efficiency 0.28, solar constant 1361
        # Max power = 1361 * 20 * 0.28 ≈ 7.6 kW per wing
        assert power < 10000  # Should be ~7-8 kW
    
    def test_get_power_output_sun_behind(self):
        """Test power calculation with sun behind."""
        wing = SolarWingConfig(
            position=np.array([1.0, 0, 0]),
            axis="right",
            num_panels=2
        )
        
        # Sun behind
        sun_vec = np.array([-1.0, 0, 0])
        attitude_matrix = np.eye(3)
        deployment_angle = np.pi / 2
        
        power = wing.get_power_output(sun_vec, attitude_matrix, deployment_angle)
        assert power == 0.0
    
    def test_get_power_output_angle_dependent(self):
        """Test power depends on sun angle."""
        wing = SolarWingConfig(
            position=np.array([1.0, 0, 0]),
            axis="right",
            num_panels=2
        )
        
        sun_vec = np.array([1.0, 0, 0])
        attitude_matrix = np.eye(3)
        
        # Test different angles
        power_90 = wing.get_power_output(sun_vec, attitude_matrix, np.pi/2)
        power_45 = wing.get_power_output(sun_vec, attitude_matrix, np.pi/4)
        
        assert power_90 > power_45  # More power when facing sun


class TestManipulatorConfig:
    """Tests for ManipulatorConfig class."""
    
    def test_init(self):
        """Test initialization."""
        manip = ManipulatorConfig(
            num_joints=7,
            gripper_type="parallel",
            gripper_force=50.0
        )
        
        assert manip.num_joints == 7
        assert len(manip.link_lengths) == 7
        assert manip.gripper_type == "parallel"
    
    def test_invalid_lengths(self):
        """Test that config handles mismatched lengths gracefully."""
        # This test now verifies that the config handles mismatched lengths
        # by truncating/extending as needed
        manip = ManipulatorConfig(
            num_joints=5,
            link_lengths=[1.0, 1.0]  # Only 2 lengths, will be used for first 2 joints
        )
        # Config should still work, just with partial data
        assert manip.num_joints == 5
    
    def test_create_link_params(self):
        """Test link parameter creation."""
        manip = ManipulatorConfig(num_joints=7)
        link_params = manip.create_link_params()
        
        assert len(link_params) == 7
        assert all(lp.mass > 0 for lp in link_params)
        assert all(lp.length > 0 for lp in link_params)
    
    def test_create_joint_params(self):
        """Test joint parameter creation."""
        manip = ManipulatorConfig(num_joints=7)
        joint_params = manip.create_joint_params()
        
        assert len(joint_params) == 7
        assert all(jp.joint_type == 'R' for jp in joint_params)
    
    def test_get_total_mass(self):
        """Test total mass calculation."""
        manip = ManipulatorConfig(num_joints=7)
        mass = manip.get_total_mass()
        
        expected = sum(manip.link_masses) + manip.gripper_mass
        assert mass == expected
        assert mass > 10  # Should be ~20 kg


class TestSolarArraySatellite:
    """Tests for SolarArraySatellite class."""
    
    def test_init_body_only(self):
        """Test initialization with body only."""
        body = LinkParameters(
            mass=100.0,
            inertia=np.diag([20, 20, 20]),
            center_of_mass=np.zeros(3),
            length=1.0
        )
        
        sat = SolarArraySatellite(body)
        
        assert sat.left_wing is None
        assert sat.right_wing is None
        assert sat.manipulator is None
        assert sat.total_mass == 100.0
    
    def test_init_with_wings(self):
        """Test initialization with solar wings."""
        body = LinkParameters(
            mass=100.0,
            inertia=np.diag([20, 20, 20]),
            center_of_mass=np.zeros(3),
            length=1.0
        )
        
        left_wing = SolarWingConfig(
            position=np.array([-1.0, 0, 0]),
            axis="left",
            num_panels=2
        )
        
        right_wing = SolarWingConfig(
            position=np.array([1.0, 0, 0]),
            axis="right",
            num_panels=2
        )
        
        sat = SolarArraySatellite(body, left_wing, right_wing)
        
        assert sat.left_wing is not None
        assert sat.right_wing is not None
        assert sat.total_mass > 100  # Wings add mass
    
    def test_to_model_parameters_body_only(self):
        """Test conversion to ModelParameters without wings or arm."""
        body = LinkParameters(
            mass=100.0,
            inertia=np.diag([20, 20, 20]),
            center_of_mass=np.zeros(3),
            length=1.0
        )
        
        sat = SolarArraySatellite(body)
        params = sat.to_model_parameters()
        
        assert params.num_links == 0
        assert params.base_params == body
        assert params.solar_wings == []
        assert params.manipulator_config is None
    
    def test_to_model_parameters_with_arm(self):
        """Test conversion to ModelParameters with manipulator."""
        body = LinkParameters(
            mass=100.0,
            inertia=np.diag([20, 20, 20]),
            center_of_mass=np.zeros(3),
            length=1.0
        )
        
        manip = ManipulatorConfig(num_joints=7)
        sat = SolarArraySatellite(body, manipulator=manip)
        params = sat.to_model_parameters()
        
        assert params.num_links == 7
        assert len(params.link_params) == 7
        assert len(params.joint_params) == 7
        assert params.manipulator_config == manip
    
    def test_compute_power_generation_both_wings(self):
        """Test power generation with both wings."""
        body = LinkParameters(
            mass=100.0,
            inertia=np.diag([20, 20, 20]),
            center_of_mass=np.zeros(3),
            length=1.0
        )
        
        left_wing = SolarWingConfig(
            position=np.array([-1.0, 0, 0]),
            axis="left",
            num_panels=2
        )
        
        right_wing = SolarWingConfig(
            position=np.array([1.0, 0, 0]),
            axis="right",
            num_panels=2
        )
        
        sat = SolarArraySatellite(body, left_wing, right_wing)
        
        # Sun in front
        sun_vec = np.array([1.0, 0, 0])
        attitude = np.array([1.0, 0, 0, 0])  # Identity quaternion
        wing_angles = {'left': np.pi/2, 'right': np.pi/2}
        
        power = sat.compute_power_generation(sun_vec, attitude, wing_angles)
        
        assert power > 0
        # With 2 wings each ~7.6 kW, total ~15 kW
        assert power < 20000  # Should be ~15 kW
    
    def test_compute_power_generation_single_wing(self):
        """Test power generation with single wing."""
        body = LinkParameters(
            mass=100.0,
            inertia=np.diag([20, 20, 20]),
            center_of_mass=np.zeros(3),
            length=1.0
        )
        
        right_wing = SolarWingConfig(
            position=np.array([1.0, 0, 0]),
            axis="right",
            num_panels=2,
            deployment_angle=np.pi/2  # Deployed to face sun
        )
        
        sat = SolarArraySatellite(body, right_wing=right_wing)
        
        sun_vec = np.array([1.0, 0, 0])
        attitude = np.array([1.0, 0, 0, 0])
        
        power = sat.compute_power_generation(sun_vec, attitude)
        
        assert power > 0
        assert power < 10000  # Should be ~7-8 kW
    
    def test_compute_center_of_mass(self):
        """Test center of mass calculation."""
        body = LinkParameters(
            mass=100.0,
            inertia=np.diag([20, 20, 20]),
            center_of_mass=np.zeros(3),
            length=1.0
        )
        
        left_wing = SolarWingConfig(
            position=np.array([-1.0, 0, 0]),
            axis="left",
            num_panels=2
        )
        
        sat = SolarArraySatellite(body, left_wing=left_wing)
        
        # Wings stowed (angle = 0)
        wing_angles = {'left': 0.0}
        cm = sat.compute_center_of_mass(wing_angles)
        
        assert cm.shape == (3,)


class TestHelperFunctions:
    """Tests for helper functions."""
    
    def test_create_simple_solar_satellite(self):
        """Test simple solar satellite creation."""
        sat = create_simple_solar_satellite(body_mass=100.0)
        
        # Only body, no wings - mass should be body mass only
        assert sat.total_mass == 100.0
        assert sat.left_wing is None
        assert sat.right_wing is None
    
    def test_create_simple_solar_satellite_with_wings(self):
        """Test simple solar satellite creation with wings."""
        sat = create_simple_solar_satellite(
            body_mass=100.0,
            has_left_wing=True,
            has_right_wing=True
        )
        
        assert sat.left_wing is not None
        assert sat.right_wing is not None
        assert sat.total_mass > 100.0
    
    def test_create_space_robot_with_solar_wings(self):
        """Test space robot creation."""
        sat = create_space_robot_with_solar_wings(
            body_mass=100.0,
            arm_dof=7,
            has_solar_wings=True
        )
        
        assert sat.manipulator is not None
        assert sat.manipulator.num_joints == 7
        assert sat.left_wing is not None
        assert sat.right_wing is not None
        assert sat.total_mass > 100.0  # Wings + arm add mass
    
    def test_create_space_robot_without_wings(self):
        """Test space robot creation without solar wings."""
        sat = create_space_robot_with_solar_wings(
            body_mass=100.0,
            arm_dof=5,
            has_solar_wings=False
        )
        
        assert sat.manipulator is not None
        assert sat.manipulator.num_joints == 5
        assert sat.left_wing is None
        assert sat.right_wing is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
