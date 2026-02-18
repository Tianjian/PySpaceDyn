"""Control algorithms."""

from .classical import (
    PIDController,
    PDController,
    LQRController,
    FeedforwardController,
    CascadeController
)

from .advanced import (
    AdaptiveController,
    RobustController,
    HInfinityController,
    MPCController,
    GainScheduledController
)

from .solar_deployment import (
    SolarDeploymentController,
    SunTrackingController,
    VibrationSuppressor,
    DeploymentPhase,
    DeploymentSequence
)

from .reaction_space import (
    ReactionSpaceController,
    BaseReactionCompensator,
    TaskPriorityController,
    CoupledDynamicsController,
    ReactionConfig
)

__all__ = [
    # Classical controllers
    "PIDController",
    "PDController",
    "LQRController",
    "FeedforwardController",
    "CascadeController",
    # Advanced controllers
    "AdaptiveController",
    "RobustController",
    "HInfinityController",
    "MPCController",
    "GainScheduledController",
    # Solar deployment controllers
    "SolarDeploymentController",
    "SunTrackingController",
    "VibrationSuppressor",
    "DeploymentPhase",
    "DeploymentSequence",
    # Reaction space controllers
    "ReactionSpaceController",
    "BaseReactionCompensator",
    "TaskPriorityController",
    "CoupledDynamicsController",
    "ReactionConfig",
]
