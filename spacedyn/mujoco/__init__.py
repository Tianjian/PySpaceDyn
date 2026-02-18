"""
MuJoCo integration module for PySpaceDyn.

This module provides integration with MuJoCo physics engine for high-performance
simulation and visualization of space robots.

Main components:
    - MujocoModelBuilder: Build MuJoCo XML models from ModelParameters
    - MujocoSimulator: Manage simulation loops and state synchronization
    - Sensors: Various sensor models (Gyroscope, StarSensor, Accelerometer)
    - Actuators: Actuator models (ReactionWheel, Thruster, MagneticTorquer)
    - SolarArrayMuJoCoBuilder: Build models for satellites with solar arrays
    - OrbitalRobotSimulator: Coupled orbital-attitude-manipulator simulator
    - MissionScenarios: Predefined mission scenarios for space robots
"""

from .builder import MujocoModelBuilder, create_mujoco_model_from_parameters
from .simulator import MujocoSimulator
from .sensors import Gyroscope, StarSensor, Accelerometer, Magnetometer
from .actuators import (
    ReactionWheel, Thruster, MagneticTorquer, ControlMomentGyroscope
)
from .solar_array_builder import (
    SolarArrayMuJoCoBuilder,
    OrbitalRobotSimulator,
    create_mujoco_model_from_satellite,
)
from .mission_scenarios import (
    MissionScenarios,
    MissionExecutor,
    MissionPlanner,
    MissionPhase,
    MissionState,
    PhaseStatus
)
from .solar_visualization import (
    SolarArrayVisualization,
    plot_solar_panel_efficiency,
    PlotType,
    TimeSeriesData
)
from .animation import (
    MuJoCoAnimator,
    SolarDeploymentAnimator,
    ManipulatorAnimator,
    MissionAnimator,
    create_spacecraft_animator
)

__all__ = [
    'MujocoModelBuilder',
    'create_mujoco_model_from_parameters',
    'MujocoSimulator',
    'Gyroscope',
    'StarSensor',
    'Accelerometer',
    'Magnetometer',
    'ReactionWheel',
    'Thruster',
    'MagneticTorquer',
    'ControlMomentGyroscope',
    # Solar array integration
    'SolarArrayMuJoCoBuilder',
    'OrbitalRobotSimulator',
    'create_mujoco_model_from_satellite',
    # Mission scenarios
    'MissionScenarios',
    'MissionExecutor',
    'MissionPlanner',
    'MissionPhase',
    'MissionState',
    'PhaseStatus',
    # Visualization
    'SolarArrayVisualization',
    'plot_solar_panel_efficiency',
    'PlotType',
    'TimeSeriesData',
    # Animation
    'MuJoCoAnimator',
    'SolarDeploymentAnimator',
    'ManipulatorAnimator',
    'MissionAnimator',
    'create_spacecraft_animator',
]
