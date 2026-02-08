"""
MuJoCo integration module for PySpaceDyn.

This module provides integration with MuJoCo physics engine for high-performance
simulation and visualization of space robots.

Main components:
    - MujocoModelBuilder: Build MuJoCo XML models from ModelParameters
    - MujocoSimulator: Manage simulation loops and state synchronization
    - Sensors: Various sensor models (Gyroscope, StarSensor, Accelerometer)
    - Actuators: Actuator models (ReactionWheel, Thruster, MagneticTorquer)
"""

from .builder import MujocoModelBuilder, create_mujoco_model_from_parameters
from .simulator import MujocoSimulator
from .sensors import Gyroscope, StarSensor, Accelerometer, Magnetometer
from .actuators import (
    ReactionWheel, Thruster, MagneticTorquer, ControlMomentGyroscope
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
]
