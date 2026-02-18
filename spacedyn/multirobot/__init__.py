"""Multi-robot system module."""

from .multi_robot_system import MultiRobotSystem
from .formation_control import FormationControl
from .collision_avoidance import CollisionAvoidance
from .task_allocation import TaskAllocation, Task, RobotCapabilities

__all__ = [
    "MultiRobotSystem",
    "FormationControl",
    "CollisionAvoidance",
    "TaskAllocation",
    "Task",
    "RobotCapabilities",
]
