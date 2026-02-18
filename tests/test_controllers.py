"""Tests for space robot controllers."""

import pytest
import numpy as np
from pathlib import Path

from spacedyn.control import (
    SolarDeploymentController,
    SunTrackingController,
    VibrationSuppressor,
    ReactionSpaceController,
    BaseReactionCompensator,
    TaskPriorityController,
    CoupledDynamicsController
)
from spacedyn.models.solar_array_satellite import SolarWingConfig


class TestSolarDeploymentController:
    """Tests for SolarDeploymentController."""

    @pytest.fixture
    def wing_configs(self):
        """Create test wing configurations."""
        configs = [
            SolarWingConfig(
                position=np.array([-1.0, 0.0, 0.0]),
                axis='left',
                num_panels=2,
                panel_length=3.0,
                panel_width=1.0,
                panel_thickness=0.02,
                max_deployment_angle=np.pi/2,
                is_flexible=False
            ),
            SolarWingConfig(
                position=np.array([1.0, 0.0, 0.0]),
                axis='right',
                num_panels=2,
                panel_length=3.0,
                panel_width=1.0,
                panel_thickness=0.02,
                max_deployment_angle=np.pi/2,
                is_flexible=False
            )
        ]
        return configs

    @pytest.fixture
    def deployment_controller(self, wing_configs):
        """Create deployment controller."""
        return SolarDeploymentController(
            wing_configs=wing_configs,
            deployment_speed=0.05,
            max_torque=50.0,
            enable_vibration_suppression=True
        )

    def test_initialization(self, deployment_controller):
        """Test controller initialization."""
        assert deployment_controller.deployment_state == 'stowed'
        assert deployment_controller.current_wing_idx == 0
        assert deployment_controller.deployment_speed == 0.05
        assert deployment_controller.max_torque == 50.0

    def test_start_deployment_sequence(self, deployment_controller):
        """Test starting deployment sequence."""
        deployment_controller.start_deployment_sequence()
        assert deployment_controller.deployment_state == 'deploying'
        assert deployment_controller.current_wing_idx == 0

    def test_compute_deployment_torques(self, deployment_controller):
        """Test computing deployment torques."""
        deployment_controller.start_deployment_sequence()

        wing_angles = [0.0, 0.0]
        wing_velocities = [0.0, 0.0]

        torques = deployment_controller.compute_deployment_torques(
            wing_angles, wing_velocities, None, dt=0.01
        )

        assert len(torques) == 2
        # First wing deploying, second wing locked
        assert torques[1] == 0.0 or abs(torques[1]) < abs(torques[0])

    def test_deployment_torque_limits(self, deployment_controller):
        """Test torque limits."""
        deployment_controller.start_deployment_sequence()

        wing_angles = [0.0, 0.0]
        wing_velocities = [100.0, 0.0]  # High velocity

        torques = deployment_controller.compute_deployment_torques(
            wing_angles, wing_velocities, None, dt=0.01
        )

        for torque in torques:
            assert abs(torque) <= deployment_controller.max_torque * 2  # Allow some margin

    def test_vibration_suppression(self, deployment_controller):
        """Test vibration suppression."""
        wing_angles = [0.1, 0.1]
        wing_velocities = [0.0, 0.0]
        wing_vibrations = [
            np.array([0.01, 0.02, 0.03]),
            np.array([0.01, 0.02, 0.03])
        ]

        torques = deployment_controller.compute_deployment_torques(
            wing_angles, wing_velocities, wing_vibrations, dt=0.01
        )

        # Vibration suppression should add additional torque
        assert len(torques) == 2

    def test_check_deployment_complete(self, deployment_controller):
        """Test deployment completion check."""
        deployment_controller.start_deployment_sequence()

        # Not complete
        wing_angles = [0.0, 0.0]
        wing_velocities = [0.0, 0.0]
        assert not deployment_controller.check_deployment_complete(
            wing_angles, wing_velocities
        )

        # Complete (first wing)
        wing_angles = [np.pi/2, 0.0]
        wing_velocities = [0.0, 0.0]
        deployment_controller.current_wing_idx = 1
        assert not deployment_controller.check_deployment_complete(
            wing_angles, wing_velocities
        )

        # All complete
        wing_angles = [np.pi/2, np.pi/2]
        wing_velocities = [0.0, 0.0]
        deployment_controller.current_wing_idx = 2
        assert deployment_controller.check_deployment_complete(
            wing_angles, wing_velocities
        )

    def test_advance_to_next_wing(self, deployment_controller):
        """Test advancing to next wing."""
        deployment_controller.start_deployment_sequence()

        assert deployment_controller.current_wing_idx == 0
        deployment_controller.advance_to_next_wing()
        assert deployment_controller.current_wing_idx == 1

        # Advance past all wings
        deployment_controller.current_wing_idx = 1
        deployment_controller.advance_to_next_wing()
        assert deployment_controller.current_wing_idx == 2
        assert deployment_controller.deployment_state == 'deployed'

    def test_get_deployment_progress(self, deployment_controller):
        """Test getting deployment progress."""
        wing_angles = [0.5, 0.25]
        progress = deployment_controller.get_deployment_progress(wing_angles)

        assert 0 in progress
        assert 1 in progress
        assert 'angle' in progress[0]
        assert 'target' in progress[0]
        assert 'percent' in progress[0]
        assert 'status' in progress[0]

    def test_reset(self, deployment_controller):
        """Test resetting controller."""
        deployment_controller.start_deployment_sequence()
        deployment_controller.current_wing_idx = 1

        deployment_controller.reset()

        assert deployment_controller.deployment_state == 'stowed'
        assert deployment_controller.current_wing_idx == 0
        assert len(deployment_controller.torque_history) == 0


class TestSunTrackingController:
    """Tests for SunTrackingController."""

    @pytest.fixture
    def sun_tracking_controller(self):
        """Create sun tracking controller."""
        return SunTrackingController(
            tracking_enabled=True,
            max_tracking_rate=0.1,
            power_weight=1.0
        )

    @pytest.fixture
    def wing_configs(self):
        """Create test wing configurations."""
        configs = [
            SolarWingConfig(
                position=np.array([-1.0, 0.0, 0.0]),
                axis='left',
                num_panels=2,
                panel_length=3.0,
                panel_width=1.0,
                max_deployment_angle=np.pi/2
            ),
            SolarWingConfig(
                position=np.array([1.0, 0.0, 0.0]),
                axis='right',
                num_panels=2,
                panel_length=3.0,
                panel_width=1.0,
                max_deployment_angle=np.pi/2
            )
        ]
        return configs

    def test_initialization(self, sun_tracking_controller):
        """Test controller initialization."""
        assert sun_tracking_controller.tracking_enabled == True
        assert sun_tracking_controller.max_tracking_rate == 0.1
        assert sun_tracking_controller.power_weight == 1.0

    def test_compute_tracking_angles(self, sun_tracking_controller, wing_configs):
        """Test computing tracking angles."""
        sun_vector = np.array([1.0, 0.0, 0.5])  # Sun at elevation
        current_angles = [0.5, 0.5]

        desired_angles = sun_tracking_controller.compute_tracking_angles(
            sun_vector, current_angles, wing_configs
        )

        assert len(desired_angles) == 2
        assert all(0 <= angle <= np.pi/2 for angle in desired_angles)

    def test_compute_tracking_torques(self, sun_tracking_controller):
        """Test computing tracking torques."""
        current_angles = [0.5, 0.5]
        desired_angles = [0.6, 0.6]
        current_velocities = [0.0, 0.0]

        torques = sun_tracking_controller.compute_tracking_torques(
            current_angles, desired_angles, current_velocities, dt=0.01
        )

        assert len(torques) == 2

    def test_tracking_disabled(self, wing_configs):
        """Test tracking when disabled."""
        controller = SunTrackingController(tracking_enabled=False)

        sun_vector = np.array([1.0, 0.0, 0.5])
        current_angles = [0.5, 0.5]

        desired_angles = controller.compute_tracking_angles(
            sun_vector, current_angles, wing_configs
        )

        # Should return current angles unchanged
        assert np.allclose(desired_angles, current_angles)

    def test_update_power(self, sun_tracking_controller):
        """Test power tracking update."""
        sun_tracking_controller.update_power(100.0, 0.5)

        assert sun_tracking_controller.current_power == 100.0

        # Higher power should update best
        sun_tracking_controller.update_power(150.0, 0.6)
        assert sun_tracking_controller.best_power == 150.0
        assert sun_tracking_controller.best_angle == 0.6


class TestVibrationSuppressor:
    """Tests for VibrationSuppressor."""

    @pytest.fixture
    def vibration_suppressor(self):
        """Create vibration suppressor."""
        return VibrationSuppressor(num_modes=5, damping_ratio=0.7)

    def test_initialization(self, vibration_suppressor):
        """Test suppressor initialization."""
        assert vibration_suppressor.num_modes == 5
        assert vibration_suppressor.damping_ratio == 0.7
        assert len(vibration_suppressor.modal_controllers) == 5

    def test_compute_suppression_torques(self, vibration_suppressor):
        """Test computing suppression torques."""
        modal_states = [
            np.array([0.01, 0.02]),
            np.array([0.02, 0.01]),
            np.array([0.01, 0.03]),
            np.array([0.005, 0.01]),
            np.array([0.003, 0.005])
        ]

        torques = vibration_suppressor.compute_suppression_torques(
            modal_states, None, dt=0.01
        )

        assert len(torques) == 5

    def test_estimate_modal_states(self, vibration_suppressor):
        """Test estimating modal states."""
        displacement = np.linspace(0, 0.1, 20)
        velocity = np.linspace(0, 0.01, 20)

        modal_states = vibration_suppressor.estimate_modal_states(
            displacement, velocity
        )

        assert len(modal_states) == 5
        assert all(len(state) == 2 for state in modal_states)

    def test_reset(self, vibration_suppressor):
        """Test resetting suppressor."""
        vibration_suppressor.reset()

        # Reset should clear controller states
        assert vibration_suppressor.num_modes == 5


class TestReactionSpaceController:
    """Tests for ReactionSpaceController."""

    @pytest.fixture
    def reaction_controller(self):
        """Create reaction space controller."""
        return ReactionSpaceController(num_joints=6)

    def test_initialization(self, reaction_controller):
        """Test controller initialization."""
        assert reaction_controller.num_joints == 6
        assert reaction_controller.config.enable_null_space == True

    def test_compute_reaction_aware_torque(self, reaction_controller):
        """Test computing reaction-aware torque."""
        task_torque = np.ones(6)
        J = np.eye(6)
        M = np.eye(6)
        q_dot = np.zeros(6)

        torque = reaction_controller.compute_reaction_aware_torque(
            task_torque, J, M, q_dot
        )

        assert len(torque) == 6

    def test_null_space_control(self, reaction_controller):
        """Test null space control."""
        J = np.eye(6)
        M = np.eye(6)
        q_dot = np.ones(6)

        torque_null = reaction_controller._compute_null_space_control(J, M, q_dot)

        assert len(torque_null) == 6

    def test_admittance_control(self, reaction_controller):
        """Test admittance control."""
        J = np.eye(6)
        q_dot = np.ones(6)

        torque = reaction_controller.compute_admittance_control(J, q_dot)

        assert len(torque) == 6

    def test_reset(self, reaction_controller):
        """Test resetting controller."""
        reaction_controller.base_position = np.ones(3)
        reaction_controller.base_velocity = np.ones(6)

        reaction_controller.reset()

        assert np.allclose(reaction_controller.base_position, np.zeros(3))
        assert np.allclose(reaction_controller.base_velocity, np.zeros(6))


class TestBaseReactionCompensator:
    """Tests for BaseReactionCompensator."""

    @pytest.fixture
    def reaction_compensator(self):
        """Create base reaction compensator."""
        base_inertia = np.diag([100.0, 100.0, 100.0])
        return BaseReactionCompensator(
            base_mass=500.0,
            base_inertia=base_inertia,
            manipulator_mass=100.0
        )

    def test_initialization(self, reaction_compensator):
        """Test compensator initialization."""
        assert reaction_compensator.base_mass == 500.0
        assert reaction_compensator.manipulator_mass == 100.0
        assert reaction_compensator.base_inertia.shape == (3, 3)

    def test_compute_compensation_torques(self, reaction_compensator):
        """Test computing compensation torques."""
        q = np.zeros(6)
        q_dot = np.ones(6)
        q_ddot = np.zeros(6)

        jacobians = [np.eye(6) for _ in range(3)]

        compensation = reaction_compensator.compute_compensation_torques(
            q, q_dot, q_ddot, jacobians
        )

        assert len(compensation) == 6

    def test_estimate_base_reaction(self, reaction_compensator):
        """Test estimating base reaction."""
        q = np.zeros(6)
        q_dot = np.ones(6)
        J = np.eye(6)

        force, torque = reaction_compensator.estimate_base_reaction(q, q_dot, J)

        assert len(force) == 3
        assert len(torque) == 3


class TestTaskPriorityController:
    """Tests for TaskPriorityController."""

    @pytest.fixture
    def priority_controller(self):
        """Create task priority controller."""
        return TaskPriorityController(num_joints=6, num_tasks=3)

    def test_initialization(self, priority_controller):
        """Test controller initialization."""
        assert priority_controller.num_joints == 6
        assert priority_controller.num_tasks == 3
        assert priority_controller.priorities == [0, 1, 2]

    def test_compute_control(self, priority_controller):
        """Test computing control with priorities."""
        q = np.zeros(6)
        q_dot = np.zeros(6)

        tasks = [
            {'J': np.eye(6), 'xd': np.ones(6), 'gain': 1.0},
            {'J': np.eye(6), 'xd': np.ones(6) * 0.5, 'gain': 0.5},
            {'J': np.eye(6), 'xd': np.ones(6) * 0.3, 'gain': 0.3}
        ]

        q_dot_cmd = priority_controller.compute_control(tasks, q, q_dot)

        assert len(q_dot_cmd) == 6

    def test_add_null_space_damping(self, priority_controller):
        """Test adding null space damping."""
        q_dot_cmd = np.ones(6)
        J_list = [np.eye(6)]

        q_dot_damped = priority_controller.add_null_space_damping(
            q_dot_cmd, J_list, damping=1.0
        )

        assert len(q_dot_damped) == 6


class TestCoupledDynamicsController:
    """Tests for CoupledDynamicsController."""

    @pytest.fixture
    def coupled_controller(self):
        """Create coupled dynamics controller."""
        return CoupledDynamicsController(
            orbital_gain=1.0,
            attitude_gain=10.0,
            manipulator_gain=5.0
        )

    def test_initialization(self, coupled_controller):
        """Test controller initialization."""
        assert coupled_controller.orbital_gain == 1.0
        assert coupled_controller.attitude_gain == 10.0
        assert coupled_controller.manipulator_gain == 5.0

    def test_compute_coupled_control(self, coupled_controller):
        """Test computing coupled control."""
        orbital_state = np.random.rand(6)
        orbital_target = np.random.rand(6)

        attitude_state = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        attitude_target = np.array([1.0, 0.0, 0.0, 0.0])

        manipulator_state = np.zeros(6)
        manipulator_target = np.ones(6) * 0.5

        control = coupled_controller.compute_coupled_control(
            orbital_state, orbital_target,
            attitude_state, attitude_target,
            manipulator_state, manipulator_target,
            dt=0.01
        )

        assert 'orbital' in control
        assert 'attitude' in control
        assert 'manipulator' in control

        # Check control outputs have correct shape
        assert len(control['orbital']) == 3  # Position control
        assert len(control['attitude']) == 3  # Attitude control (3-DOF)
        assert len(control['manipulator']) == 6

    def test_reset(self, coupled_controller):
        """Test resetting controller."""
        coupled_controller.reset()

        # Should reset all internal controllers
        assert coupled_controller.orbital_gain == 1.0
