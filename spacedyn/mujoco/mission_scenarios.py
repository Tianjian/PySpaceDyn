"""Mission scenarios for space robot simulation."""

import numpy as np
from typing import List, Dict, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum

from spacedyn.orbital import OrbitalElements, OrbitalDynamics
from spacedyn.models.solar_array_satellite import (
    SolarWingConfig,
    create_space_robot_with_solar_wings
)
from spacedyn.control import (
    SolarDeploymentController,
    ReactionSpaceController,
    CoupledDynamicsController
)


class PhaseStatus(Enum):
    """Phase status enum."""
    PENDING = "pending"
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class MissionPhase:
    """Mission phase definition."""
    name: str
    duration: float
    actions: List[str] = field(default_factory=list)
    parameters: Dict[str, Any] = field(default_factory=dict)
    status: PhaseStatus = PhaseStatus.PENDING
    start_time: Optional[float] = None
    end_time: Optional[float] = None

    def is_active(self, current_time: float) -> bool:
        """Check if phase is active."""
        if self.start_time is None:
            return False
        return (self.start_time <= current_time and
                (self.end_time is None or current_time < self.end_time))

    def is_completed(self, current_time: float) -> bool:
        """Check if phase is completed."""
        if self.end_time is None:
            return False
        return current_time >= self.end_time


@dataclass
class MissionState:
    """Current mission state."""
    current_time: float = 0.0
    current_phase_idx: int = 0
    total_phases: int = 0
    success: bool = False
    failure_reason: Optional[str] = None
    telemetry: Dict[str, Any] = field(default_factory=dict)


class MissionScenarios:
    """Space robot mission scenarios.

    Provides predefined mission scenarios for space robot operations.
    """

    @staticmethod
    def solar_deployment_scenario(
        orbit: Optional[OrbitalElements] = None
    ) -> Dict:
        """Solar wing deployment scenario.

        Mission flow:
        1. Satellite enters orbit with wings stowed
        2. Initial attitude acquisition
        3. Solar wing deployment (left wing -> right wing)
        4. Post-deployment stabilization
        5. Begin power generation

        Args:
            orbit: Orbital elements (default: 700 km circular orbit)

        Returns:
            dict: Mission scenario definition
        """
        if orbit is None:
            # Create default 700 km circular orbit
            orbit = OrbitalElements(
                a=7000e3,  # Semi-major axis [m]
                e=0.001,  # Eccentricity
                i=0.0,  # Inclination [rad]
                omega=0.0,  # Argument of periapsis [rad]
                Omega=0.0,  # Longitude of ascending node [rad]
                M0=0.0  # Mean anomaly at epoch [rad]
            )

        scenario = {
            'name': 'solar_deployment',
            'duration': 300,  # 5 minutes
            'orbit': orbit,
            'phases': [
                {
                    'name': 'initialization',
                    'duration': 10,
                    'actions': ['detumble', 'attitude_capture'],
                    'parameters': {
                        'target_attitude': np.array([1.0, 0.0, 0.0, 0.0]),
                        'detumble_rate': 0.1
                    }
                },
                {
                    'name': 'left_wing_deployment',
                    'duration': 60,
                    'actions': ['deploy_left_wing'],
                    'parameters': {
                        'target_angle': np.pi / 2,
                        'deployment_speed': 0.05,
                        'max_torque': 50.0
                    }
                },
                {
                    'name': 'left_stabilization',
                    'duration': 30,
                    'actions': ['suppress_vibration'],
                    'parameters': {
                        'vibration_tolerance': 0.001
                    }
                },
                {
                    'name': 'right_wing_deployment',
                    'duration': 60,
                    'actions': ['deploy_right_wing'],
                    'parameters': {
                        'target_angle': np.pi / 2,
                        'deployment_speed': 0.05,
                        'max_torque': 50.0
                    }
                },
                {
                    'name': 'final_stabilization',
                    'duration': 140,
                    'actions': ['suppress_vibration', 'sun_tracking'],
                    'parameters': {
                        'vibration_tolerance': 0.001,
                        'enable_tracking': True
                    }
                }
            ]
        }
        return scenario

    @staticmethod
    def grasping_scenario(
        target_distance: float = 10.0
    ) -> Dict:
        """Satellite grasping scenario.

        Mission flow:
        1. Approach target satellite
        2. Visual identification and tracking
        3. Approach and capture
        4. Berthing and stabilization
        5. Operation (optional)

        Args:
            target_distance: Initial distance to target [m]

        Returns:
            dict: Mission scenario definition
        """
        scenario = {
            'name': 'satellite_grasping',
            'duration': 600,  # 10 minutes
            'target_distance': target_distance,
            'phases': [
                {
                    'name': 'approach',
                    'duration': 200,
                    'actions': ['relative_navigation', 'visual_tracking'],
                    'parameters': {
                        'target_distance': target_distance,
                        'approach_velocity': 0.5,
                        'tracking_error_tolerance': 0.1
                    }
                },
                {
                    'name': 'capture_preparation',
                    'duration': 100,
                    'actions': ['align_grasper', 'arm_positioning'],
                    'parameters': {
                        'target_position': np.array([0.5, 0, 0]),
                        'position_tolerance': 0.01,
                        'orientation_tolerance': 0.05
                    }
                },
                {
                    'name': 'grasping',
                    'duration': 50,
                    'actions': ['close_gripper', 'verify_grasp'],
                    'parameters': {
                        'gripper_force': 10.0,
                        'grasp_timeout': 30.0
                    }
                },
                {
                    'name': 'berthing',
                    'duration': 150,
                    'actions': ['pull_to_body', 'lock_docking'],
                    'parameters': {
                        'berthing_velocity': 0.1,
                        'lock_timeout': 100.0
                    }
                },
                {
                    'name': 'stabilization',
                    'duration': 100,
                    'actions': ['attitude_sync', 'reaction_compensation'],
                    'parameters': {
                        'attitude_error_tolerance': 0.01,
                        'angular_velocity_tolerance': 0.001
                    }
                }
            ]
        }
        return scenario

    @staticmethod
    def debris_removal_scenario(
        target_tumble_rate: float = 1.0
    ) -> Dict:
        """Debris removal scenario.

        Features:
        - Non-cooperative target (tumbling)
        - No attitude information
        - Limited fuel/power

        Args:
            target_tumble_rate: Target tumble rate [rad/s]

        Returns:
            dict: Mission scenario definition
        """
        scenario = {
            'name': 'debris_removal',
            'duration': 900,  # 15 minutes
            'target_tumble_rate': target_tumble_rate,
            'phases': [
                {
                    'name': 'target_search',
                    'duration': 180,
                    'actions': ['radar_scan', 'optical_tracking'],
                    'parameters': {
                        'search_radius': 1000.0,
                        'detection_threshold': 0.8
                    }
                },
                {
                    'name': 'debris_characterization',
                    'duration': 120,
                    'actions': ['estimate_tumbling', 'estimate_mass'],
                    'parameters': {
                        'tumble_tolerance': 0.1,
                        'mass_estimate_error': 0.2
                    }
                },
                {
                    'name': 'approach_and_capture',
                    'duration': 300,
                    'actions': ['tumble_matching', 'net_capture_or_grapple'],
                    'parameters': {
                        'capture_method': 'adaptive',
                        'approach_velocity': 0.3,
                        'matching_tolerance': 0.2
                    }
                },
                {
                    'name': 'deorbit',
                    'duration': 300,
                    'actions': ['thrust_burn', 'drag_device_deployment'],
                    'parameters': {
                        'delta_v_required': 100.0,
                        'drag_device_type': 'tether'
                    }
                }
            ]
        }
        return scenario


class MissionExecutor:
    """Mission executor for running scenarios.

    Manages mission phases, executes actions, and monitors progress.
    """

    def __init__(self, scenario: Dict):
        """Initialize mission executor.

        Args:
            scenario: Mission scenario definition
        """
        self.scenario = scenario
        self.phases = [
            MissionPhase(**phase) for phase in scenario['phases']
        ]
        self.state = MissionState(total_phases=len(self.phases))
        self.current_phase: Optional[MissionPhase] = None
        self.action_handlers: Dict[str, Callable] = {}
        self._started = False  # Track if mission has started

        # Register default action handlers
        self._register_default_handlers()

    def _register_default_handlers(self):
        """Register default action handlers."""
        self.action_handlers = {
            'detumble': self._handle_detumble,
            'attitude_capture': self._handle_attitude_capture,
            'deploy_left_wing': self._handle_deploy_left_wing,
            'deploy_right_wing': self._handle_deploy_right_wing,
            'suppress_vibration': self._handle_suppress_vibration,
            'sun_tracking': self._handle_sun_tracking,
            'relative_navigation': self._handle_relative_navigation,
            'visual_tracking': self._handle_visual_tracking,
            'align_grasper': self._handle_align_grasper,
            'arm_positioning': self._handle_arm_positioning,
            'close_gripper': self._handle_close_gripper,
            'verify_grasp': self._handle_verify_grasp,
            'pull_to_body': self._handle_pull_to_body,
            'lock_docking': self._handle_lock_docking,
            'attitude_sync': self._handle_attitude_sync,
            'reaction_compensation': self._handle_reaction_compensation,
        }

    def start(self):
        """Start mission execution."""
        # Don't reset time if already set (for auto-start)
        if not self._started:
            self.state.current_time = 0.0
        self.state.current_phase_idx = 0
        self._started = True
        # Start first phase
        if len(self.phases) > 0:
            self.current_phase = self.phases[0]
            self.current_phase.status = PhaseStatus.ACTIVE
            self.current_phase.start_time = self.state.current_time
            self.current_phase.end_time = self.state.current_time + self.current_phase.duration

    def step(self, dt: float, telemetry: Dict[str, Any]) -> Dict[str, Any]:
        """Execute one time step.

        Args:
            dt: Time step [s]
            telemetry: Current telemetry data

        Returns:
            dict: Action commands and status
        """
        # Auto-start if not started (before updating time)
        if not self._started and self.current_phase is None:
            self.start()

        self.state.current_time += dt
        self.state.telemetry = telemetry

        commands = {
            'actions': [],
            'parameters': {},
            'status': 'running'
        }

        # Check if current phase is complete
        if self.current_phase is not None:
            if self.current_phase.is_completed(self.state.current_time):
                self._advance_phase()

        # Execute current phase actions
        if self.current_phase is not None and self.current_phase.is_active(self.state.current_time):
            for action in self.current_phase.actions:
                if action in self.action_handlers:
                    result = self.action_handlers[action](
                        telemetry,
                        self.current_phase.parameters
                    )
                    commands['actions'].append(action)
                    commands['parameters'][action] = result

        # Check mission completion
        if self._is_mission_complete():
            commands['status'] = 'completed'
            if not self.state.success:
                self.state.success = True

        return commands

    def _advance_phase(self):
        """Advance to next phase."""
        if self.current_phase is not None:
            # Mark current phase as completed
            self.current_phase.status = PhaseStatus.COMPLETED
            self.current_phase.end_time = self.state.current_time

            # Move to next phase
            self.state.current_phase_idx += 1

            if self.state.current_phase_idx < len(self.phases):
                self.current_phase = self.phases[self.state.current_phase_idx]
                self.current_phase.status = PhaseStatus.ACTIVE
                self.current_phase.start_time = self.state.current_time
                self.current_phase.end_time = self.state.current_time + self.current_phase.duration
            else:
                # Mission complete
                self.current_phase = None
                self.state.success = True

    def _is_mission_complete(self) -> bool:
        """Check if mission is complete."""
        return self.current_phase is None or self.state.current_phase_idx >= len(self.phases)

    # Action handlers (simplified implementations)
    def _handle_detumble(self, telemetry: Dict, params: Dict) -> Dict:
        """Handle detumble action."""
        return {'target_angular_velocity': np.zeros(3)}

    def _handle_attitude_capture(self, telemetry: Dict, params: Dict) -> Dict:
        """Handle attitude capture action."""
        target_attitude = params.get('target_attitude', np.array([1.0, 0.0, 0.0, 0.0]))
        return {'target_attitude': target_attitude}

    def _handle_deploy_left_wing(self, telemetry: Dict, params: Dict) -> Dict:
        """Handle left wing deployment."""
        return {
            'wing': 'left',
            'target_angle': params.get('target_angle', np.pi/2),
            'deployment_speed': params.get('deployment_speed', 0.05)
        }

    def _handle_deploy_right_wing(self, telemetry: Dict, params: Dict) -> Dict:
        """Handle right wing deployment."""
        return {
            'wing': 'right',
            'target_angle': params.get('target_angle', np.pi/2),
            'deployment_speed': params.get('deployment_speed', 0.05)
        }

    def _handle_suppress_vibration(self, telemetry: Dict, params: Dict) -> Dict:
        """Handle vibration suppression."""
        return {'enable_suppression': True}

    def _handle_sun_tracking(self, telemetry: Dict, params: Dict) -> Dict:
        """Handle sun tracking."""
        return {'enable_tracking': True}

    def _handle_relative_navigation(self, telemetry: Dict, params: Dict) -> Dict:
        """Handle relative navigation."""
        return {
            'target_distance': params.get('target_distance', 10.0),
            'approach_velocity': params.get('approach_velocity', 0.5)
        }

    def _handle_visual_tracking(self, telemetry: Dict, params: Dict) -> Dict:
        """Handle visual tracking."""
        return {'enable_tracking': True}

    def _handle_align_grasper(self, telemetry: Dict, params: Dict) -> Dict:
        """Handle grasper alignment."""
        return {
            'target_position': params.get('target_position', np.array([0.5, 0, 0])),
            'position_tolerance': params.get('position_tolerance', 0.01)
        }

    def _handle_arm_positioning(self, telemetry: Dict, params: Dict) -> Dict:
        """Handle arm positioning."""
        return {'target_joint_angles': np.zeros(7)}

    def _handle_close_gripper(self, telemetry: Dict, params: Dict) -> Dict:
        """Handle gripper closing."""
        return {
            'gripper_force': params.get('gripper_force', 10.0),
            'close_gripper': True
        }

    def _handle_verify_grasp(self, telemetry: Dict, params: Dict) -> Dict:
        """Handle grasp verification."""
        return {'verify_grasp': True}

    def _handle_pull_to_body(self, telemetry: Dict, params: Dict) -> Dict:
        """Handle pulling to body."""
        return {
            'berthing_velocity': params.get('berthing_velocity', 0.1),
            'pull_to_body': True
        }

    def _handle_lock_docking(self, telemetry: Dict, params: Dict) -> Dict:
        """Handle docking locking."""
        return {'lock_docking': True}

    def _handle_attitude_sync(self, telemetry: Dict, params: Dict) -> Dict:
        """Handle attitude synchronization."""
        return {'sync_attitude': True}

    def _handle_reaction_compensation(self, telemetry: Dict, params: Dict) -> Dict:
        """Handle reaction compensation."""
        return {'enable_compensation': True}

    def get_progress(self) -> Dict:
        """Get mission progress."""
        completed_phases = sum(
            1 for phase in self.phases
            if phase.status == PhaseStatus.COMPLETED
        )
        progress = {
            'current_phase': self.state.current_phase_idx,
            'completed_phases': completed_phases,
            'total_phases': self.state.total_phases,
            'current_time': self.state.current_time,
            'total_time': self.scenario.get('duration', 0),
            'time_percent': (self.state.current_time / max(self.scenario.get('duration', 1), 1)) * 100,
            'phase_percent': (completed_phases / max(self.state.total_phases, 1)) * 100
        }
        return progress

    def register_handler(self, action_name: str, handler: Callable):
        """Register custom action handler.

        Args:
            action_name: Name of action
            handler: Handler function
        """
        self.action_handlers[action_name] = handler


class MissionPlanner:
    """Mission planner for generating and customizing scenarios.

    Provides methods to customize existing scenarios or create new ones.
    """

    @staticmethod
    def create_custom_scenario(
        name: str,
        phases: List[Dict],
        duration: float,
        parameters: Optional[Dict] = None
    ) -> Dict:
        """Create custom mission scenario.

        Args:
            name: Scenario name
            phases: List of phase definitions
            duration: Total mission duration [s]
            parameters: Additional scenario parameters

        Returns:
            dict: Custom scenario definition
        """
        scenario = {
            'name': name,
            'duration': duration,
            'phases': phases
        }

        if parameters is not None:
            scenario.update(parameters)

        return scenario

    @staticmethod
    def modify_phase(
        scenario: Dict,
        phase_name: str,
        modifications: Dict
    ) -> Dict:
        """Modify a phase in the scenario.

        Args:
            scenario: Original scenario
            phase_name: Name of phase to modify
            modifications: Modifications to apply

        Returns:
            dict: Modified scenario
        """
        modified_scenario = scenario.copy()
        modified_scenario['phases'] = []

        for phase in scenario['phases']:
            if phase['name'] == phase_name:
                modified_phase = phase.copy()
                modified_phase.update(modifications)
                modified_scenario['phases'].append(modified_phase)
            else:
                modified_scenario['phases'].append(phase)

        return modified_scenario

    @staticmethod
    def add_phase(
        scenario: Dict,
        new_phase: Dict,
        insert_after: Optional[str] = None
    ) -> Dict:
        """Add a phase to the scenario.

        Args:
            scenario: Original scenario
            new_phase: New phase to add
            insert_after: Insert after this phase name (None = append at end)

        Returns:
            dict: Modified scenario
        """
        modified_scenario = scenario.copy()
        modified_scenario['phases'] = []

        for phase in scenario['phases']:
            modified_scenario['phases'].append(phase)
            if insert_after is not None and phase['name'] == insert_after:
                modified_scenario['phases'].append(new_phase)

        if insert_after is None:
            modified_scenario['phases'].append(new_phase)

        # Update duration
        modified_scenario['duration'] = sum(
            phase['duration'] for phase in modified_scenario['phases']
        )

        return modified_scenario
