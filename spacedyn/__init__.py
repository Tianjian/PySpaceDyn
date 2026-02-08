"""
PySpaceDyn - Python Spacecraft Dynamics Simulation Framework

A Python-based replacement for the MATLAB SpaceDyn toolbox for spacecraft
and space robotics dynamics simulation.
"""

__version__ = "0.1.0"
__author__ = "PySpaceDyn Team"

# Import core modules
from .models import ModelParameters, SpaceDynState, LinkParameters, JointParameters
from .dynamics import CoordinateTransforms, Kinematics, Dynamics

__all__ = [
    "__version__",
    "__author__",
    "ModelParameters",
    "SpaceDynState",
    "LinkParameters",
    "JointParameters",
    "CoordinateTransforms",
    "Kinematics",
    "Dynamics",
]
