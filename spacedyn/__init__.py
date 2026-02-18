"""
PySpaceDyn - Python Spacecraft Dynamics Simulation Framework

A Python-based replacement for the MATLAB SpaceDyn toolbox for spacecraft
and space robotics dynamics simulation.
"""

__version__ = "0.2.0"
__author__ = "PySpaceDyn Team"

# Import core modules
from .models import ModelParameters, SpaceDynState, LinkParameters, JointParameters
from .dynamics import CoordinateTransforms, Kinematics, Dynamics

# Import orbital dynamics (Phase 4)
from .orbital import (
    OrbitalDynamics,
    AttitudeDynamics,
    AttitudeState,
    OrbitalElements,
    KeplerOrbit,
)

# Import multi-robot system (Phase 4)
from .multirobot import (
    MultiRobotSystem,
    FormationControl,
    CollisionAvoidance,
    TaskAllocation,
)

# Import flexible body dynamics (Phase 4)
from .flexible import (
    FlexibleBody,
    ModalAnalysis,
    SolarArray,
    Antenna,
)

__all__ = [
    "__version__",
    "__author__",
    # Core modules
    "ModelParameters",
    "SpaceDynState",
    "LinkParameters",
    "JointParameters",
    "CoordinateTransforms",
    "Kinematics",
    "Dynamics",
    # Orbital dynamics
    "OrbitalDynamics",
    "AttitudeDynamics",
    "AttitudeState",
    "OrbitalElements",
    "KeplerOrbit",
    # Multi-robot system
    "MultiRobotSystem",
    "FormationControl",
    "CollisionAvoidance",
    "TaskAllocation",
    # Flexible body dynamics
    "FlexibleBody",
    "ModalAnalysis",
    "SolarArray",
    "Antenna",
]
