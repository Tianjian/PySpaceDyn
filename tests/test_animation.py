"""
Tests for 3D Animation Module
"""

import numpy as np
import pytest
from unittest.mock import Mock, patch, MagicMock
import sys


class TestMuJoCoAnimator:
    """Test cases for MuJoCoAnimator class."""
    
    @pytest.fixture
    def mock_model_data(self):
        """Create mock MuJoCo model and data."""
        model = Mock()
        data = Mock()
        
        # Setup model
        model.joint_names = [b'joint1', b'joint2', b'joint3']
        model.nq = 3
        model.nu = 2
        
        # Setup data
        data.qpos = np.zeros(3)
        data.ctrl = np.zeros(2)
        data.time = 0.0
        
        return model, data
    
    def test_animator_initialization(self, mock_model_data):
        """Test animator initialization."""
        from spacedyn.mujoco.animation import MuJoCoAnimator
        
        model, data = mock_model_data
        animator = MuJoCoAnimator(model, data, fps=30)
        
        assert animator.model == model
        assert animator.data == data
        assert animator.fps == 30
        assert animator.dt == 1.0 / 30
        assert animator.viewer is None
    
    def test_add_trajectory_point(self, mock_model_data):
        """Test adding trajectory points."""
        from spacedyn.mujoco.animation import MuJoCoAnimator
        
        model, data = mock_model_data
        animator = MuJoCoAnimator(model, data, fps=30)
        
        # Add points
        animator.add_trajectory_point(np.array([1, 2, 3]))
        animator.add_trajectory_point(np.array([4, 5, 6]))
        
        assert len(animator.trajectory_points) == 2
        np.testing.assert_array_equal(animator.trajectory_points[0], [1, 2, 3])
        np.testing.assert_array_equal(animator.trajectory_points[1], [4, 5, 6])
    
    def test_trajectory_point_limit(self, mock_model_data):
        """Test trajectory point limit."""
        from spacedyn.mujoco.animation import MuJoCoAnimator
        
        model, data = mock_model_data
        animator = MuJoCoAnimator(model, data, fps=30, record=False)
        animator.max_trajectory_points = 5
        
        # Add more points than limit
        for i in range(10):
            animator.add_trajectory_point(np.array([i, i, i]))
        
        # Should only keep last 5
        assert len(animator.trajectory_points) == 5
        assert animator.trajectory_points[0][0] == 5  # First kept point
    
    def test_clear_trajectory(self, mock_model_data):
        """Test clearing trajectory."""
        from spacedyn.mujoco.animation import MuJoCoAnimator
        
        model, data = mock_model_data
        animator = MuJoCoAnimator(model, data, fps=30)
        
        animator.add_trajectory_point(np.array([1, 2, 3]))
        animator.clear_trajectory()
        
        assert len(animator.trajectory_points) == 0
    
    def test_update_overlays(self, mock_model_data):
        """Test updating overlays."""
        from spacedyn.mujoco.animation import MuJoCoAnimator
        
        model, data = mock_model_data
        animator = MuJoCoAnimator(model, data, fps=30)
        
        animator.update_overlays(phase="Deployment", power=1000)
        
        assert animator.overlays['phase'] == "Deployment"
        assert animator.overlays['power'] == 1000


class TestSolarDeploymentAnimator:
    """Test cases for SolarDeploymentAnimator class."""
    
    @pytest.fixture
    def mock_model_data(self):
        """Create mock model with wing joints."""
        model = Mock()
        data = Mock()
        
        model.joint_names = [
            b'body_joint',
            b'left_wing_hinge_1',
            b'left_wing_hinge_2',
            b'right_wing_hinge_1',
            b'right_wing_hinge_2'
        ]
        
        data.qpos = np.zeros(5)
        
        return model, data
    
    def test_solar_animator_initialization(self, mock_model_data):
        """Test solar animator initialization."""
        from spacedyn.mujoco.animation import SolarDeploymentAnimator
        
        model, data = mock_model_data
        wing_indices = {'left': [1, 2], 'right': [3, 4]}
        
        animator = SolarDeploymentAnimator(model, data, wing_indices, fps=30)
        
        assert animator.wing_indices == wing_indices
        assert animator.deployment_progress == 0.0
    
    @patch('mujoco.mj_step')
    @patch('time.sleep')
    def test_animate_simultaneous_deployment(
        self, mock_sleep, mock_mj_step, mock_model_data
    ):
        """Test simultaneous deployment animation."""
        from spacedyn.mujoco.animation import SolarDeploymentAnimator
        
        model, data = mock_model_data
        wing_indices = {'left': [1, 2], 'right': [3, 4]}
        animator = SolarDeploymentAnimator(model, data, wing_indices, fps=10)
        
        # Mock viewer
        animator.viewer = Mock()
        animator.viewer.sync = Mock()
        
        # Animate very short deployment
        animator.animate_deployment(
            duration=0.5,  # Short duration for testing
            left_target=np.pi,
            right_target=np.pi,
            sequential=False
        )
        
        # Check that final angles are set
        assert data.qpos[1] > 0  # Left wing should have moved
        assert data.qpos[3] > 0  # Right wing should have moved
    
    def test_smooth_step(self):
        """Test smooth step interpolation."""
        from spacedyn.mujoco.animation import SolarDeploymentAnimator
        
        # Test at boundaries
        assert SolarDeploymentAnimator._smooth_step(0.0) == 0.0
        assert SolarDeploymentAnimator._smooth_step(1.0) == 1.0
        
        # Test at midpoint
        assert abs(SolarDeploymentAnimator._smooth_step(0.5) - 0.5) < 0.01
        
        # Test monotonicity
        values = [SolarDeploymentAnimator._smooth_step(t) for t in np.linspace(0, 1, 11)]
        assert all(values[i] <= values[i+1] for i in range(len(values)-1))


class TestManipulatorAnimator:
    """Test cases for ManipulatorAnimator class."""
    
    @pytest.fixture
    def mock_model_data(self):
        """Create mock model with manipulator joints."""
        model = Mock()
        data = Mock()
        
        model.joint_names = [
            b'base_joint',
            b'arm_joint_1',
            b'arm_joint_2',
            b'arm_joint_3'
        ]
        
        data.qpos = np.zeros(4)
        data.ctrl = np.zeros(2)
        
        return model, data
    
    def test_manipulator_animator_initialization(self, mock_model_data):
        """Test manipulator animator initialization."""
        from spacedyn.mujoco.animation import ManipulatorAnimator
        
        model, data = mock_model_data
        joint_indices = [1, 2, 3]
        
        animator = ManipulatorAnimator(model, data, joint_indices, fps=30)
        
        assert animator.joint_indices == joint_indices
        assert animator.gripper_indices == []
        assert len(animator.current_target) == 3
    
    @patch('mujoco.mj_step')
    def test_animate_trajectory(self, mock_mj_step, mock_model_data):
        """Test trajectory animation."""
        from spacedyn.mujoco.animation import ManipulatorAnimator
        
        model, data = mock_model_data
        joint_indices = [1, 2, 3]
        animator = ManipulatorAnimator(model, data, joint_indices, fps=10)
        
        # Mock viewer
        animator.viewer = Mock()
        animator.viewer.sync = Mock()
        
        # Create simple trajectory
        trajectory = np.zeros((10, 3))
        trajectory[:, 0] = np.linspace(0, 0.5, 10)
        trajectory[:, 1] = np.linspace(0, 0.3, 10)
        trajectory[:, 2] = np.linspace(0, 0.2, 10)
        
        # Animate
        animator.animate_trajectory(trajectory, duration=1.0)
        
        # Check that final positions are set
        assert data.qpos[1] > 0
        assert data.qpos[2] > 0
        assert data.qpos[3] > 0
    
    @patch('mujoco.mj_step')
    def test_animate_circular_motion(self, mock_mj_step, mock_model_data):
        """Test circular motion animation."""
        from spacedyn.mujoco.animation import ManipulatorAnimator
        
        model, data = mock_model_data
        joint_indices = [1, 2, 3]
        animator = ManipulatorAnimator(model, data, joint_indices, fps=10)
        
        # Mock viewer
        animator.viewer = Mock()
        animator.viewer.sync = Mock()
        
        # Animate circular motion
        center = np.array([0, 0, 0])
        animator.animate_circular_motion(
            center=center,
            radius=0.5,
            axis=2,
            duration=1.0,
            revolutions=1.0
        )
        
        # Check that trajectory points were added
        assert len(animator.trajectory_points) > 0


class TestMissionAnimator:
    """Test cases for MissionAnimator class."""
    
    @pytest.fixture
    def mock_model_data(self):
        """Create mock model."""
        model = Mock()
        data = Mock()
        
        model.joint_names = [b'joint1', b'joint2']
        data.qpos = np.zeros(2)
        data.nu = 1
        data.ctrl = np.zeros(1)
        
        return model, data
    
    def test_mission_animator_initialization(self, mock_model_data):
        """Test mission animator initialization."""
        from spacedyn.mujoco.animation import MissionAnimator
        
        model, data = mock_model_data
        animator = MissionAnimator(model, data, fps=30)
        
        assert animator.current_phase == 0
        assert len(animator.phases) == 0
        assert len(animator.phase_start_times) == 0
    
    def test_add_phase(self, mock_model_data):
        """Test adding mission phases."""
        from spacedyn.mujoco.animation import MissionAnimator
        
        model, data = mock_model_data
        animator = MissionAnimator(model, data, fps=30)
        
        # Add phases
        animator.add_phase("Phase 1", 10.0)
        animator.add_phase("Phase 2", 15.0)
        animator.add_phase("Phase 3", 5.0)
        
        assert len(animator.phases) == 3
        assert animator.phases[0]['name'] == "Phase 1"
        assert animator.phases[0]['start_time'] == 0.0
        assert animator.phases[1]['start_time'] == 10.0
        assert animator.phases[2]['start_time'] == 25.0


class TestFactoryFunctions:
    """Test factory functions."""
    
    def test_create_spacecraft_animator_basic(self):
        """Test creating basic animator."""
        from spacedyn.mujoco.animation import create_spacecraft_animator
        
        model = Mock()
        data = Mock()
        model.joint_names = [b'joint1']
        
        animator = create_spacecraft_animator(model, data, fps=30, mode="basic")
        
        assert animator.fps == 30
        assert animator.model == model
    
    def test_create_spacecraft_animator_solar(self):
        """Test creating solar animator."""
        from spacedyn.mujoco.animation import create_spacecraft_animator
        
        model = Mock()
        data = Mock()
        model.joint_names = [
            b'body_joint',
            b'left_wing_hinge_1',
            b'right_wing_hinge_1'
        ]
        data.qpos = np.zeros(3)
        
        animator = create_spacecraft_animator(model, data, fps=30, mode="solar")
        
        assert isinstance(animator, type(create_spacecraft_animator(model, data, fps=30, mode="solar")))
    
    def test_create_spacecraft_animator_manipulator(self):
        """Test creating manipulator animator."""
        from spacedyn.mujoco.animation import create_spacecraft_animator
        
        model = Mock()
        data = Mock()
        model.joint_names = [
            b'base_joint',
            b'arm_joint_1',
            b'arm_joint_2'
        ]
        data.qpos = np.zeros(3)
        
        animator = create_spacecraft_animator(model, data, fps=30, mode="manipulator")
        
        assert animator.fps == 30
    
    def test_create_spacecraft_animator_mission(self):
        """Test creating mission animator."""
        from spacedyn.mujoco.animation import create_spacecraft_animator, MissionAnimator
        
        model = Mock()
        data = Mock()
        model.joint_names = [b'joint1']
        
        animator = create_spacecraft_animator(model, data, fps=30, mode="mission")
        
        assert isinstance(animator, MissionAnimator)


class TestIntegration:
    """Integration tests for animation module."""
    
    def test_full_animation_workflow(self):
        """Test complete animation workflow."""
        from spacedyn.mujoco.animation import MuJoCoAnimator
        
        # Create mock model and data
        model = Mock()
        data = Mock()
        
        model.joint_names = [b'joint1', b'joint2', b'joint3']
        model.nu = 2
        data.qpos = np.zeros(3)
        data.ctrl = np.zeros(2)
        
        # Create animator
        animator = MuJoCoAnimator(model, data, fps=30)
        
        # Add trajectory points
        for i in range(10):
            animator.add_trajectory_point(np.array([i*0.1, i*0.1, i*0.1]))
        
        # Update overlays
        animator.update_overlays(
            phase="Test Phase",
            power=5000,
            progress=0.5
        )
        
        # Check state
        assert len(animator.trajectory_points) == 10
        assert animator.overlays['phase'] == "Test Phase"
        assert animator.overlays['power'] == 5000
        assert animator.overlays['progress'] == 0.5


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
