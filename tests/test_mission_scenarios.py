"""Tests for mission scenarios."""

import pytest
import numpy as np

from spacedyn.mujoco import (
    MissionScenarios,
    MissionExecutor,
    MissionPlanner,
    MissionPhase,
    MissionState,
    PhaseStatus
)
from spacedyn.orbital import OrbitalElements


class TestMissionScenarios:
    """Tests for MissionScenarios class."""

    def test_solar_deployment_scenario(self):
        """Test solar deployment scenario creation."""
        scenario = MissionScenarios.solar_deployment_scenario()

        assert scenario['name'] == 'solar_deployment'
        assert scenario['duration'] == 300
        assert 'orbit' in scenario
        assert len(scenario['phases']) == 5

        # Check phases
        phase_names = [phase['name'] for phase in scenario['phases']]
        expected_phases = [
            'initialization',
            'left_wing_deployment',
            'left_stabilization',
            'right_wing_deployment',
            'final_stabilization'
        ]
        assert phase_names == expected_phases

    def test_solar_deployment_with_custom_orbit(self):
        """Test solar deployment with custom orbit."""
        orbit = OrbitalElements(
            a=8000e3, e=0.001, i=0.0, omega=0.0, Omega=0.0, M0=0.0
        )
        scenario = MissionScenarios.solar_deployment_scenario(orbit=orbit)

        assert scenario['orbit'] == orbit

    def test_grasping_scenario(self):
        """Test satellite grasping scenario creation."""
        scenario = MissionScenarios.grasping_scenario(target_distance=15.0)

        assert scenario['name'] == 'satellite_grasping'
        assert scenario['duration'] == 600
        assert scenario['target_distance'] == 15.0
        assert len(scenario['phases']) == 5

        # Check phases
        phase_names = [phase['name'] for phase in scenario['phases']]
        expected_phases = [
            'approach',
            'capture_preparation',
            'grasping',
            'berthing',
            'stabilization'
        ]
        assert phase_names == expected_phases

    def test_debris_removal_scenario(self):
        """Test debris removal scenario creation."""
        scenario = MissionScenarios.debris_removal_scenario(target_tumble_rate=2.0)

        assert scenario['name'] == 'debris_removal'
        assert scenario['duration'] == 900
        assert scenario['target_tumble_rate'] == 2.0
        assert len(scenario['phases']) == 4

        # Check phases
        phase_names = [phase['name'] for phase in scenario['phases']]
        expected_phases = [
            'target_search',
            'debris_characterization',
            'approach_and_capture',
            'deorbit'
        ]
        assert phase_names == expected_phases


class TestMissionPhase:
    """Tests for MissionPhase class."""

    @pytest.fixture
    def phase(self):
        """Create test phase."""
        return MissionPhase(
            name='test_phase',
            duration=10.0,
            actions=['test_action'],
            parameters={'param1': 1.0}
        )

    def test_initialization(self, phase):
        """Test phase initialization."""
        assert phase.name == 'test_phase'
        assert phase.duration == 10.0
        assert phase.actions == ['test_action']
        assert phase.parameters == {'param1': 1.0}
        assert phase.status == PhaseStatus.PENDING
        assert phase.start_time is None
        assert phase.end_time is None

    def test_is_active(self, phase):
        """Test phase active status."""
        # Not started
        assert not phase.is_active(current_time=0.0)

        # Started but not ended
        phase.start_time = 5.0
        phase.end_time = 15.0
        assert phase.is_active(current_time=10.0)

        # Ended
        assert not phase.is_active(current_time=20.0)

    def test_is_completed(self, phase):
        """Test phase completed status."""
        # No end time
        assert not phase.is_completed(current_time=0.0)

        # Not yet completed
        phase.end_time = 10.0
        assert not phase.is_completed(current_time=5.0)

        # Completed
        assert phase.is_completed(current_time=15.0)


class TestMissionExecutor:
    """Tests for MissionExecutor class."""

    @pytest.fixture
    def solar_scenario(self):
        """Create solar deployment scenario."""
        return MissionScenarios.solar_deployment_scenario()

    @pytest.fixture
    def executor(self, solar_scenario):
        """Create mission executor."""
        return MissionExecutor(solar_scenario)

    def test_initialization(self, executor, solar_scenario):
        """Test executor initialization."""
        assert executor.scenario == solar_scenario
        assert len(executor.phases) == len(solar_scenario['phases'])
        assert executor.state.current_time == 0.0
        assert executor.state.current_phase_idx == 0

    def test_start(self, executor):
        """Test starting mission."""
        executor.start()

        assert executor.state.current_time == 0.0
        assert executor.state.current_phase_idx == 0  # First phase
        assert executor.current_phase is not None
        assert executor.current_phase.status == PhaseStatus.ACTIVE

    def test_step_before_start(self, executor):
        """Test stepping before mission start."""
        telemetry = {'test': 'data'}
        # Auto-start happens in step, but start() resets time
        # So first step triggers start which resets time to 0, then dt is added
        commands = executor.step(dt=0.1, telemetry=telemetry)

        # After auto-start, time should be dt (start resets to 0, then step adds dt)
        assert executor.state.current_time == 0.1
        # Should auto-start
        assert executor.current_phase is not None

    def test_step(self, executor):
        """Test stepping mission."""
        executor.start()

        telemetry = {'test': 'data'}
        commands = executor.step(dt=0.1, telemetry=telemetry)

        assert executor.state.current_time == 0.1
        assert 'actions' in commands
        assert 'status' in commands

    def test_phase_transition(self, executor):
        """Test phase transitions."""
        executor.start()

        # Advance past first phase (10 seconds)
        for _ in range(110):  # More than 10 seconds
            telemetry = {'test': 'data'}
            executor.step(dt=0.1, telemetry=telemetry)

        # Should have moved to next phase (phase 1 or beyond)
        assert executor.state.current_phase_idx >= 1

    def test_get_progress(self, executor):
        """Test getting mission progress."""
        progress = executor.get_progress()

        assert 'current_phase' in progress
        assert 'completed_phases' in progress
        assert 'total_phases' in progress
        assert 'current_time' in progress
        assert 'total_time' in progress
        assert 'time_percent' in progress
        assert 'phase_percent' in progress

    def test_register_handler(self, executor):
        """Test registering custom handler."""
        def custom_handler(telemetry, params):
            return {'custom': True}

        executor.register_handler('custom_action', custom_handler)

        assert 'custom_action' in executor.action_handlers

    def test_action_handlers_exist(self, executor):
        """Test that default action handlers exist."""
        expected_handlers = [
            'detumble',
            'attitude_capture',
            'deploy_left_wing',
            'deploy_right_wing',
            'suppress_vibration',
            'sun_tracking',
            'relative_navigation',
            'visual_tracking',
            'align_grasper',
            'arm_positioning',
            'close_gripper',
            'verify_grasp',
            'pull_to_body',
            'lock_docking',
            'attitude_sync',
            'reaction_compensation'
        ]

        for handler in expected_handlers:
            assert handler in executor.action_handlers

    def test_mission_completion(self, executor):
        """Test mission completion detection."""
        executor.start()

        # Fast-forward to end (300 seconds)
        total_duration = executor.scenario['duration']
        num_steps = int(total_duration / 0.1)

        completed = False
        for i in range(num_steps + 10):  # Add extra steps to ensure completion
            telemetry = {'test': 'data'}
            commands = executor.step(dt=0.1, telemetry=telemetry)

            if commands.get('status') == 'completed':
                completed = True
                break

        # Check final state
        assert completed or executor.state.success
        assert executor._is_mission_complete()


class TestMissionPlanner:
    """Tests for MissionPlanner class."""

    def test_create_custom_scenario(self):
        """Test creating custom scenario."""
        phases = [
            {'name': 'phase1', 'duration': 10, 'actions': ['action1']},
            {'name': 'phase2', 'duration': 20, 'actions': ['action2']}
        ]

        scenario = MissionPlanner.create_custom_scenario(
            name='custom',
            phases=phases,
            duration=30,
            parameters={'param1': 'value1'}
        )

        assert scenario['name'] == 'custom'
        assert scenario['duration'] == 30
        assert len(scenario['phases']) == 2
        assert scenario['param1'] == 'value1'

    def test_modify_phase(self):
        """Test modifying a phase."""
        scenario = MissionScenarios.solar_deployment_scenario()

        modified = MissionPlanner.modify_phase(
            scenario,
            'left_wing_deployment',
            {'duration': 100, 'deployment_speed': 0.1}
        )

        # Find modified phase
        modified_phase = None
        for phase in modified['phases']:
            if phase['name'] == 'left_wing_deployment':
                modified_phase = phase
                break

        assert modified_phase is not None
        assert modified_phase['duration'] == 100
        assert modified_phase['deployment_speed'] == 0.1

    def test_add_phase(self):
        """Test adding a phase."""
        scenario = MissionScenarios.solar_deployment_scenario()

        new_phase = {
            'name': 'extra_phase',
            'duration': 50,
            'actions': ['extra_action']
        }

        modified = MissionPlanner.add_phase(
            scenario,
            new_phase,
            insert_after='initialization'
        )

        # Check phase count
        assert len(modified['phases']) == len(scenario['phases']) + 1

        # Check phase insertion
        phase_names = [phase['name'] for phase in modified['phases']]
        assert 'extra_phase' in phase_names

        # Check position
        extra_idx = phase_names.index('extra_phase')
        assert extra_idx == 1  # After 'initialization'

    def test_add_phase_at_end(self):
        """Test adding phase at end."""
        scenario = MissionScenarios.solar_deployment_scenario()

        new_phase = {
            'name': 'final_extra',
            'duration': 50,
            'actions': ['final_action']
        }

        modified = MissionPlanner.add_phase(scenario, new_phase)

        # Check phase count
        assert len(modified['phases']) == len(scenario['phases']) + 1

        # Check position (should be at end)
        phase_names = [phase['name'] for phase in modified['phases']]
        assert phase_names[-1] == 'final_extra'

    def test_duration_update(self):
        """Test duration update when adding phase."""
        scenario = MissionScenarios.solar_deployment_scenario()
        original_duration = scenario['duration']

        new_phase = {'name': 'extra', 'duration': 100, 'actions': []}
        modified = MissionPlanner.add_phase(scenario, new_phase)

        assert modified['duration'] == original_duration + 100


class TestPhaseStatus:
    """Tests for PhaseStatus enum."""

    def test_enum_values(self):
        """Test enum values."""
        assert PhaseStatus.PENDING.value == "pending"
        assert PhaseStatus.ACTIVE.value == "active"
        assert PhaseStatus.COMPLETED.value == "completed"
        assert PhaseStatus.FAILED.value == "failed"

    def test_enum_comparisons(self):
        """Test enum comparisons."""
        status = PhaseStatus.PENDING
        assert status == PhaseStatus.PENDING
        assert status != PhaseStatus.ACTIVE


class TestMissionState:
    """Tests for MissionState dataclass."""

    def test_initialization(self):
        """Test mission state initialization."""
        state = MissionState(
            current_time=10.0,
            current_phase_idx=2,
            total_phases=5,
            success=False
        )

        assert state.current_time == 10.0
        assert state.current_phase_idx == 2
        assert state.total_phases == 5
        assert state.success is False
        assert state.failure_reason is None
        assert state.telemetry == {}

    def test_with_failure(self):
        """Test mission state with failure."""
        state = MissionState(
            failure_reason="Test failure"
        )

        assert state.failure_reason == "Test failure"
        assert state.success is False

    def test_with_telemetry(self):
        """Test mission state with telemetry."""
        telemetry = {
            'attitude': np.array([1.0, 0.0, 0.0, 0.0]),
            'power': 1000.0
        }

        state = MissionState(telemetry=telemetry)

        assert 'attitude' in state.telemetry
        assert 'power' in state.telemetry
