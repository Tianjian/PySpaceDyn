"""Solar array deployment controllers."""

import numpy as np
import time
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass, field

from .classical import PIDController, PDController
from ..models.solar_array_satellite import SolarWingConfig


@dataclass
class DeploymentPhase:
    """Solar wing deployment phase."""
    name: str
    start_angle: float
    end_angle: float
    duration: float
    max_angular_velocity: float


@dataclass
class DeploymentSequence:
    """Deployment sequence for multiple wings."""
    phases: List[DeploymentPhase] = field(default_factory=list)
    parallel: bool = False  # True: deploy wings in parallel, False: sequential


class SolarDeploymentController:
    """Solar array deployment controller.

    Controls the deployment of solar wings with vibration suppression
    and reaction torque compensation.

    Attributes:
        wing_configs: Solar wing configurations
        deployment_speed: Deployment speed [rad/s]
        max_torque: Maximum deployment torque [Nm]
    """

    def __init__(
        self,
        wing_configs: List[SolarWingConfig],
        deployment_speed: float = 0.05,
        max_torque: float = 50.0,
        enable_vibration_suppression: bool = True
    ):
        """Initialize deployment controller.

        Args:
            wing_configs: Solar wing configurations
            deployment_speed: Deployment speed [rad/s]
            max_torque: Maximum deployment torque [Nm]
            enable_vibration_suppression: Enable active vibration suppression
        """
        self.wing_configs = wing_configs
        self.deployment_speed = deployment_speed
        self.max_torque = max_torque
        self.enable_vibration_suppression = enable_vibration_suppression

        # Controllers
        self.position_ctrl = PDController(kp=20.0, kd=10.0)
        self.velocity_ctrl = PIDController(kp=5.0, ki=0.1, kd=2.0)
        self.vibration_ctrl = PIDController(kp=100.0, kd=30.0, ki=1.0)

        # State
        self.deployment_state = 'stowed'  # stowed, deploying, deployed
        self.start_time = None
        self.current_wing_idx = 0  # Index of wing being deployed
        self.deployment_sequence = self._create_default_sequence()

        # History
        self.torque_history: List[np.ndarray] = []
        self.angle_history: List[np.ndarray] = []
        self.vibration_history: List[np.ndarray] = []

    def _create_default_sequence(self) -> DeploymentSequence:
        """Create default deployment sequence."""
        phases = []

        for i, config in enumerate(self.wing_configs):
            phase = DeploymentPhase(
                name=f"wing_{i}",
                start_angle=0.0,
                end_angle=config.max_deployment_angle,
                duration=config.max_deployment_angle / self.deployment_speed,
                max_angular_velocity=self.deployment_speed
            )
            phases.append(phase)

        return DeploymentSequence(phases=phases, parallel=False)

    def start_deployment_sequence(self):
        """Start deployment sequence."""
        self.deployment_state = 'deploying'
        self.start_time = time.time()
        self.current_wing_idx = 0

        # Reset controllers
        self.position_ctrl.reset()
        self.velocity_ctrl.reset()
        self.vibration_ctrl.reset()

    def reset(self):
        """Reset controller state."""
        self.deployment_state = 'stowed'
        self.start_time = None
        self.current_wing_idx = 0
        self.torque_history.clear()
        self.angle_history.clear()
        self.vibration_history.clear()

        # Reset controllers
        self.position_ctrl.reset()
        self.velocity_ctrl.reset()
        self.vibration_ctrl.reset()

    def compute_deployment_torques(
        self,
        wing_angles: List[float],
        wing_velocities: List[float],
        wing_vibrations: Optional[List[np.ndarray]] = None,
        dt: Optional[float] = None
    ) -> np.ndarray:
        """Compute deployment torques.

        Args:
            wing_angles: Solar wing angles [rad]
            wing_velocities: Solar wing angular velocities [rad/s]
            wing_vibrations: Solar wing vibration states (optional)
            dt: Time step [s]

        Returns:
            np.ndarray: Deployment torques [Nm]
        """
        torques = []

        for i, config in enumerate(self.wing_configs):
            if i < len(wing_angles) and i < len(wing_velocities):
                if (self.deployment_state == 'deploying' and
                    i == self.current_wing_idx):

                    # Wing currently being deployed
                    target_angle = config.max_deployment_angle
                    current_angle = wing_angles[i]
                    current_velocity = wing_velocities[i]

                    # Phase angle (smooth deployment profile)
                    phase = self._compute_deployment_profile(
                        i, current_angle, target_angle
                    )

                    # Position control
                    angle_error = phase - current_angle
                    pos_torque = self.position_ctrl.control(
                        angle_error, current_velocity, dt
                    )

                    # Velocity limiting
                    if abs(current_velocity) > self.deployment_speed:
                        velocity_error = np.sign(current_velocity) * self.deployment_speed - current_velocity
                        vel_torque = self.velocity_ctrl.control(velocity_error, 0, dt)
                        pos_torque += vel_torque

                    # Vibration suppression (if enabled and available)
                    vib_torque = 0.0
                    if (self.enable_vibration_suppression and
                        wing_vibrations is not None and i < len(wing_vibrations)):

                        vib_torque = self._compute_vibration_suppression(
                            wing_vibrations[i], dt
                        )

                    # Total torque
                    total_torque = pos_torque + vib_torque

                    # Limit torque
                    total_torque = np.clip(total_torque, -self.max_torque, self.max_torque)

                    torques.append(total_torque)

                elif self.deployment_state == 'deployed' or i < self.current_wing_idx:
                    # Deployed wings: high damping for locking
                    if i < len(wing_velocities):
                        locking_torque = -1000.0 * wing_velocities[i]
                        torques.append(locking_torque)
                    else:
                        torques.append(0.0)
                else:
                    # Wings not yet deployed: locked at 0
                    if i < len(wing_velocities):
                        locking_torque = -5000.0 * wing_velocities[i] - 10000.0 * wing_angles[i]
                        torques.append(locking_torque)
                    else:
                        torques.append(0.0)
            else:
                torques.append(0.0)

        # Store history
        self.torque_history.append(np.array(torques))
        self.angle_history.append(np.array(wing_angles))
        if wing_vibrations is not None:
            self.vibration_history.append([v.copy() for v in wing_vibrations])

        return np.array(torques)

    def _compute_deployment_profile(
        self,
        wing_idx: int,
        current_angle: float,
        target_angle: float
    ) -> float:
        """Compute deployment profile (smooth trajectory).

        Args:
            wing_idx: Wing index
            current_angle: Current angle
            target_angle: Target angle

        Returns:
            float: Desired angle
        """
        # Smooth sigmoid profile
        progress = current_angle / target_angle if target_angle != 0 else 0

        # S-curve profile for smooth start/stop
        if progress < 0.1:
            # Acceleration phase
            profile = 0.5 * (1 - np.cos(np.pi * progress / 0.1)) * target_angle * 0.1
        elif progress > 0.9:
            # Deceleration phase
            profile = 0.1 * target_angle + 0.5 * (1 - np.cos(np.pi * (progress - 0.9) / 0.1)) * target_angle * 0.9
        else:
            # Constant velocity phase
            profile = current_angle + self.deployment_speed * 0.01

        # Clamp to target
        profile = min(profile, target_angle)

        return profile

    def _compute_vibration_suppression(
        self,
        vibration_state: np.ndarray,
        dt: Optional[float]
    ) -> float:
        """Compute vibration suppression torque.

        Args:
            vibration_state: Vibration state (modal amplitudes)
            dt: Time step

        Returns:
            float: Suppression torque
        """
        if len(vibration_state) == 0:
            return 0.0

        # Modal control: dampen vibration modes
        suppression_torque = 0.0

        for mode_idx in range(min(3, len(vibration_state))):
            # Dampen first few modes
            mode_amplitude = vibration_state[mode_idx]
            ctrl_torque = self.vibration_ctrl.control(
                mode_amplitude, 0.0, dt
            )
            suppression_torque += ctrl_torque * 0.3

        return suppression_torque

    def check_deployment_complete(
        self,
        wing_angles: List[float],
        wing_velocities: List[float],
        wing_vibrations: Optional[List[np.ndarray]] = None
    ) -> bool:
        """Check if deployment is complete.

        Args:
            wing_angles: Solar wing angles [rad]
            wing_velocities: Solar wing angular velocities [rad/s]
            wing_vibrations: Solar wing vibration states (optional)

        Returns:
            bool: True if deployment is complete
        """
        # Check if all wings are deployed
        if self.current_wing_idx >= len(self.wing_configs):
            # Check final conditions
            for i, config in enumerate(self.wing_configs):
                if i < len(wing_angles):
                    angle_error = abs(config.max_deployment_angle - wing_angles[i])

                    # Angle tolerance
                    angle_ok = angle_error < 0.01  # ~0.5 degrees

                    # Velocity tolerance
                    vel_ok = abs(wing_velocities[i]) < 0.001 if i < len(wing_velocities) else True

                    # Vibration tolerance (if enabled)
                    vib_ok = True
                    if (self.enable_vibration_suppression and
                        wing_vibrations is not None and i < len(wing_vibrations)):

                        vib_ok = all(np.linalg.norm(vib) < 0.001 for vib in wing_vibrations[i:i+1])

                    if not (angle_ok and vel_ok and vib_ok):
                        return False

            return True

        return False

    def advance_to_next_wing(self):
        """Advance to next wing in deployment sequence."""
        self.current_wing_idx += 1

        # Check if all wings are deployed
        if self.current_wing_idx >= len(self.wing_configs):
            self.deployment_state = 'deployed'

    def get_deployment_progress(self, wing_angles: List[float]) -> Dict:
        """Get deployment progress.

        Args:
            wing_angles: Solar wing angles [rad]

        Returns:
            dict: Deployment progress info
        """
        progress = {}

        for i, config in enumerate(self.wing_configs):
            if i < len(wing_angles):
                target_angle = config.max_deployment_angle
                current_angle = wing_angles[i]
                progress[i] = {
                    'angle': current_angle,
                    'target': target_angle,
                    'percent': (current_angle / target_angle * 100) if target_angle > 0 else 100.0,
                    'status': 'deployed' if current_angle >= target_angle - 0.01 else 'deploying'
                }

        return progress


class SunTrackingController:
    """Sun tracking controller for solar arrays.

    Orients solar wings to maximize power generation.

    Attributes:
        tracking_enabled: Enable sun tracking
        max_tracking_rate: Maximum tracking rate [rad/s]
        power_weight: Weight for power optimization
    """

    def __init__(
        self,
        tracking_enabled: bool = True,
        max_tracking_rate: float = 0.1,
        power_weight: float = 1.0
    ):
        """Initialize sun tracking controller.

        Args:
            tracking_enabled: Enable sun tracking
            max_tracking_rate: Maximum tracking rate [rad/s]
            power_weight: Weight for power optimization
        """
        self.tracking_enabled = tracking_enabled
        self.max_tracking_rate = max_tracking_rate
        self.power_weight = power_weight

        # Controller
        self.tracking_ctrl = PDController(kp=10.0, kd=5.0)

        # State
        self.current_power = 0.0
        self.best_power = 0.0
        self.best_angle = 0.0

    def compute_tracking_angles(
        self,
        sun_vector: np.ndarray,
        current_angles: List[float],
        wing_configs: List[SolarWingConfig]
    ) -> List[float]:
        """Compute optimal tracking angles.

        Args:
            sun_vector: Sun direction vector [ECI coordinates]
            current_angles: Current wing angles [rad]
            wing_configs: Solar wing configurations

        Returns:
            List[float]: Optimal tracking angles [rad]
        """
        if not self.tracking_enabled:
            return current_angles

        # Compute desired angles based on sun position
        # Simplified: align panel normal with sun vector
        desired_angles = []

        for i, config in enumerate(wing_configs):
            # Sun elevation angle (simplified)
            sun_elevation = np.arcsin(np.clip(sun_vector[2], -1, 1))

            # Desired angle: perpendicular to sun vector
            if config.axis == 'left':
                desired_angle = np.pi/2 - sun_elevation
            else:  # right
                desired_angle = np.pi/2 + sun_elevation

            # Clamp to deployment limits
            desired_angle = np.clip(
                desired_angle,
                0.0,
                config.max_deployment_angle
            )

            desired_angles.append(desired_angle)

        return desired_angles

    def compute_tracking_torques(
        self,
        current_angles: List[float],
        desired_angles: List[float],
        current_velocities: List[float],
        dt: Optional[float] = None
    ) -> np.ndarray:
        """Compute tracking control torques.

        Args:
            current_angles: Current wing angles [rad]
            desired_angles: Desired wing angles [rad]
            current_velocities: Current wing velocities [rad/s]
            dt: Time step [s]

        Returns:
            np.ndarray: Tracking torques [Nm]
        """
        if not self.tracking_enabled:
            return np.zeros(len(current_angles))

        torques = []

        for i, (current_angle, desired_angle, current_velocity) in enumerate(
            zip(current_angles, desired_angles, current_velocities)
        ):
            # PD control
            angle_error = desired_angle - current_angle
            torque = self.tracking_ctrl.control(angle_error, current_velocity, dt)

            # Limit rate
            if abs(current_velocity) > self.max_tracking_rate:
                velocity_error = np.sign(current_velocity) * self.max_tracking_rate - current_velocity
                torque -= 5.0 * velocity_error

            torques.append(torque)

        return np.array(torques)

    def update_power(
        self,
        power: float,
        angle: float
    ):
        """Update power tracking info.

        Args:
            power: Current power output
            angle: Current wing angle
        """
        self.current_power = power

        if power > self.best_power:
            self.best_power = power
            self.best_angle = angle


class VibrationSuppressor:
    """Active vibration suppressor for flexible solar arrays.

    Uses modal control to suppress vibrations during and after deployment.

    Attributes:
        num_modes: Number of vibration modes to control
        damping_ratio: Target damping ratio
    """

    def __init__(
        self,
        num_modes: int = 5,
        damping_ratio: float = 0.7
    ):
        """Initialize vibration suppressor.

        Args:
            num_modes: Number of vibration modes to control
            damping_ratio: Target damping ratio
        """
        self.num_modes = num_modes
        self.damping_ratio = damping_ratio

        # Modal controllers
        self.modal_controllers = [
            PIDController(kp=100.0, ki=0.5, kd=50.0)
            for _ in range(num_modes)
        ]

        # Modal frequencies (typical solar array values)
        self.modal_frequencies = np.array([
            0.5, 1.2, 2.1, 3.5, 5.0
        ])  # Hz

    def compute_suppression_torques(
        self,
        modal_states: List[np.ndarray],
        target_modal_states: Optional[List[np.ndarray]] = None,
        dt: Optional[float] = None
    ) -> np.ndarray:
        """Compute vibration suppression torques.

        Args:
            modal_states: Current modal states (amplitude, velocity) for each mode
            target_modal_states: Target modal states (default: zeros)
            dt: Time step [s]

        Returns:
            np.ndarray: Suppression torques
        """
        if target_modal_states is None:
            target_modal_states = [np.zeros_like(state) for state in modal_states]

        torques = []

        for i, (ctrl, state, target) in enumerate(
            zip(self.modal_controllers, modal_states, target_modal_states)
        ):
            if i >= self.num_modes:
                break

            # Modal control: drive state to zero
            if len(state) >= 2:
                amplitude = state[0]
                velocity = state[1]
                target_amplitude = target[0]

                error = amplitude - target_amplitude
                torque = ctrl.control(error, velocity, dt)
            else:
                torque = 0.0

            torques.append(torque)

        return np.array(torques)

    def estimate_modal_states(
        self,
        wing_displacement: np.ndarray,
        wing_velocity: np.ndarray
    ) -> List[np.ndarray]:
        """Estimate modal states from physical displacement.

        Args:
            wing_displacement: Physical displacement along wing
            wing_velocity: Physical velocity along wing

        Returns:
            List of modal states (amplitude, velocity)
        """
        # Simplified modal estimation using FFT
        # In practice, would use proper modal analysis

        if len(wing_displacement) < 10:
            # Not enough data, return zeros
            return [np.zeros(2) for _ in range(self.num_modes)]

        modal_states = []

        for freq in self.modal_frequencies[:self.num_modes]:
            # Estimate modal amplitude (simplified)
            # In practice, would use proper mode shapes
            amplitude = np.mean(np.abs(wing_displacement)) / self.num_modes
            velocity = np.mean(np.abs(wing_velocity)) / self.num_modes

            modal_states.append(np.array([amplitude, velocity]))

        return modal_states

    def reset(self):
        """Reset all controllers."""
        for ctrl in self.modal_controllers:
            ctrl.reset()
