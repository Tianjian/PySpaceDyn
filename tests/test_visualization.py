"""
Tests for solar array visualization module.
"""

import numpy as np
import pytest
import os
from spacedyn.mujoco import SolarArrayVisualization, plot_solar_panel_efficiency


class TestSolarArrayVisualization:
    """Tests for SolarArrayVisualization class"""
    
    @pytest.fixture
    def viz(self):
        """Create visualization instance"""
        return SolarArrayVisualization(figsize=(10, 8))
    
    @pytest.fixture
    def sample_time_series(self):
        """Create sample time series data"""
        times = np.linspace(0, 100, 1000)
        wing_angles = {
            'left_wing': np.linspace(0, np.pi, 1000),
            'right_wing': np.linspace(0, np.pi, 1000)
        }
        wing_velocities = {
            'left_wing': np.gradient(wing_angles['left_wing']),
            'right_wing': np.gradient(wing_angles['right_wing'])
        }
        power = np.linspace(0, 15000, 1000)
        return times, wing_angles, wing_velocities, power
    
    def test_initialization(self, viz):
        """Test visualization initialization"""
        assert viz.figsize == (10, 8)
        assert len(viz.colors) == 8
        assert viz.time_series_data == []
    
    def test_create_solar_cell_texture_xml(self):
        """Test solar cell texture XML generation"""
        xml = SolarArrayVisualization.create_solar_cell_texture_xml(cell_size=0.1)
        
        assert '<texture name="solar_cell"' in xml
        assert '<material name="solar_mat"' in xml
        assert 'texrepeat' in xml
        assert xml.strip().startswith('<!-- Solar Cell Texture -->')
    
    def test_plot_deployment_sequence(self, viz, sample_time_series, tmp_path):
        """Test deployment sequence plotting"""
        times, wing_angles, wing_velocities, power = sample_time_series
        
        save_path = str(tmp_path / "test_deployment.png")
        viz.plot_deployment_sequence(
            times,
            wing_angles,
            wing_velocities=wing_velocities,
            power=power,
            save_path=save_path
        )
        
        assert os.path.exists(save_path)
    
    def test_plot_deployment_sequence_minimal(self, viz, sample_time_series, tmp_path):
        """Test deployment sequence with minimal data"""
        times, wing_angles, _, _ = sample_time_series
        
        save_path = str(tmp_path / "test_deployment_minimal.png")
        viz.plot_deployment_sequence(
            times,
            wing_angles,
            save_path=save_path
        )
        
        assert os.path.exists(save_path)
    
    def test_plot_flexible_mode(self, viz, tmp_path):
        """Test flexible mode visualization"""
        mode_shapes = [
            np.array([0, 0.3, 0.6, 0.8, 1.0]),
            np.array([0, 0.5, 1.0, 0.5, 0.0]),
            np.array([0, -0.3, 0.6, -0.3, 0.0])
        ]
        frequencies = [0.5, 1.2, 2.8]
        wing_length = 5.0
        
        save_path = str(tmp_path / "test_modes.png")
        viz.plot_flexible_mode(
            mode_shapes,
            frequencies,
            wing_length,
            save_path=save_path
        )
        
        assert os.path.exists(save_path)
    
    def test_plot_vibration_time_history(self, viz, tmp_path):
        """Test vibration time history plotting"""
        times = np.linspace(0, 60, 600)
        vibrations = {
            'left_wing': [
                0.1 * np.sin(2*np.pi*0.5*times) * np.exp(-0.05*times),
                0.05 * np.sin(2*np.pi*1.2*times) * np.exp(-0.05*times)
            ],
            'right_wing': [
                0.08 * np.sin(2*np.pi*0.5*times) * np.exp(-0.05*times),
                0.04 * np.sin(2*np.pi*1.2*times) * np.exp(-0.05*times)
            ]
        }
        
        save_path = str(tmp_path / "test_vibration.png")
        viz.plot_vibration_time_history(
            times,
            vibrations,
            save_path=save_path
        )
        
        assert os.path.exists(save_path)
    
    def test_plot_power_generation(self, viz, tmp_path):
        """Test power generation plotting"""
        times = np.linspace(0, 300, 3000)
        power = 15000 * (1 + 0.1 * np.sin(2*np.pi*times/300))
        
        save_path = str(tmp_path / "test_power.png")
        viz.plot_power_generation(
            times,
            power,
            target_power=15000,
            save_path=save_path
        )
        
        assert os.path.exists(save_path)
    
    def test_plot_power_generation_minimal(self, viz, tmp_path):
        """Test power generation with minimal parameters"""
        times = np.linspace(0, 100, 1000)
        power = np.linspace(0, 10000, 1000)
        
        save_path = str(tmp_path / "test_power_minimal.png")
        viz.plot_power_generation(
            times,
            power,
            save_path=save_path
        )
        
        assert os.path.exists(save_path)
    
    def test_plot_attitude_dependence(self, viz, tmp_path):
        """Test attitude dependence plotting"""
        num_samples = 100
        attitude_angles = np.random.uniform(-np.pi/2, np.pi/2, (num_samples, 3))
        power = np.linspace(0, 15000, num_samples)
        sun_vector = np.array([1.0, 0, 0])
        
        save_path = str(tmp_path / "test_attitude.png")
        viz.plot_attitude_dependence(
            attitude_angles,
            power,
            sun_vector,
            save_path=save_path
        )
        
        assert os.path.exists(save_path)
    
    def test_plot_mass_breakdown(self, viz, tmp_path):
        """Test mass breakdown plotting"""
        masses = {
            'Body': 150.0,
            'Left Wing': 70.0,
            'Right Wing': 70.0,
            'Manipulator': 18.0
        }
        
        save_path = str(tmp_path / "test_mass.png")
        viz.plot_mass_breakdown(masses, save_path=save_path)
        
        assert os.path.exists(save_path)
    
    def test_plot_mission_timeline(self, viz, tmp_path):
        """Test mission timeline plotting"""
        phases = [
            {'name': 'Initialization', 'start_time': 0, 'duration': 60},
            {'name': 'Deployment', 'start_time': 60, 'duration': 60},
            {'name': 'Stabilization', 'start_time': 120, 'duration': 30},
            {'name': 'Operation', 'start_time': 150, 'duration': 120}
        ]
        
        save_path = str(tmp_path / "test_timeline.png")
        viz.plot_mission_timeline(phases, save_path=save_path)
        
        assert os.path.exists(save_path)
    
    def test_plot_controller_performance(self, viz, tmp_path):
        """Test controller performance plotting"""
        times = np.linspace(0, 30, 3000)
        reference = np.pi * (1 - np.exp(-times/10))
        actual = reference + 0.1 * np.sin(2*np.pi*times/5) * np.exp(-times/10)
        error = reference - actual
        control = 100 * error + 10 * np.gradient(error)
        
        save_path = str(tmp_path / "test_controller.png")
        viz.plot_controller_performance(
            times,
            reference,
            actual,
            control_signal=control,
            error=error,
            save_path=save_path
        )
        
        assert os.path.exists(save_path)
    
    def test_plot_controller_performance_minimal(self, viz, tmp_path):
        """Test controller performance with minimal data"""
        times = np.linspace(0, 10, 1000)
        reference = np.ones(1000)
        actual = 1 - 0.1 * np.exp(-times)
        
        save_path = str(tmp_path / "test_controller_minimal.png")
        viz.plot_controller_performance(
            times,
            reference,
            actual,
            save_path=save_path
        )
        
        assert os.path.exists(save_path)
    
    def test_create_summary_dashboard(self, viz, tmp_path):
        """Test summary dashboard creation"""
        times = np.linspace(0, 300, 3000)
        wing_angles = {
            'left_wing': np.linspace(0, np.pi, 3000),
            'right_wing': np.linspace(0, np.pi, 3000)
        }
        power = np.linspace(0, 15000, 3000)
        
        save_path = str(tmp_path / "test_dashboard.png")
        viz.create_summary_dashboard(
            times,
            wing_angles,
            power,
            save_path=save_path
        )
        
        assert os.path.exists(save_path)


def test_plot_solar_panel_efficiency(tmp_path):
    """Test solar panel efficiency plotting"""
    sun_angles = np.linspace(-90, 90, 180)
    efficiency_curve = np.cos(np.deg2rad(sun_angles))
    efficiency_curve = np.maximum(efficiency_curve, 0)
    
    save_path = str(tmp_path / "test_efficiency.png")
    plot_solar_panel_efficiency(
        sun_angles,
        efficiency_curve,
        save_path=save_path
    )
    
    assert os.path.exists(save_path)


def test_deployment_animation(tmp_path):
    """Test deployment animation creation"""
    viz = SolarArrayVisualization()
    
    times = np.linspace(0, 60, 120)
    wing_configs = {
        'left_wing': np.linspace(0, np.pi, 120),
        'right_wing': np.linspace(0, np.pi, 120)
    }
    
    save_path = str(tmp_path / "test_animation.gif")
    viz.create_deployment_animation(
        times,
        wing_configs,
        save_path=save_path,
        fps=5,
        skip_frames=2
    )
    
    assert os.path.exists(save_path)


def test_visualization_with_different_figsize():
    """Test visualization with custom figure size"""
    viz = SolarArrayVisualization(figsize=(8, 6))
    assert viz.figsize == (8, 6)


def test_visualization_colors():
    """Test that visualization has proper color palette"""
    viz = SolarArrayVisualization()
    assert len(viz.colors) == 8
    assert all(len(color) == 7 for color in viz.colors)  # Hex colors
    assert all(color.startswith('#') for color in viz.colors)
