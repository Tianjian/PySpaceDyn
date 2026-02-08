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

from .builder import MujocoModelBuilder
from .simulator import MujocoSimulator
from .sensors import Gyroscope, StarSensor, Accelerometer
from .actuators import ReactionWheel, Thruster, MagneticTorquer

__all__ = [
    'MujocoModelBuilder',
    'MujocoSimulator',
    'Gyroscope',
    'StarSensor',
    'Accelerometer',
    'ReactionWheel',
    'Thruster',
    'MagneticTorquer',
]
