"""Gym-compatible environments for reinforcement learning with PySpaceDyn."""

import numpy as np
from typing import Tuple, Optional, Dict, Any
import warnings


class SpaceDynEnv:
    """Base class for Gym-compatible PySpaceDyn environments.

    Provides a standard interface following the Gym/Gymnasium API for
    reinforcement learning with space robot dynamics.

    Attributes:
        model_parameters: PySpaceDyn ModelParameters
        observation_space: Observation space specification
        action_space: Action space specification
        dt: Simulation time step
        max_steps: Maximum episode length
        reward_scale: Scaling factor for rewards
        current_step: Current step in episode
        done: Episode termination flag
        info: Additional information dict
    """

    def __init__(
        self,
        model_parameters,
        observation_space: Tuple[str, int, float, float],
        action_space: Tuple[str, int, float, float],
        dt: float = 0.01,
        max_steps: int = 1000,
        reward_scale: float = 1.0
    ):
        """Initialize SpaceDyn environment.

        Args:
            model_parameters: PySpaceDyn ModelParameters instance
            observation_space: Tuple (type, dim, low, high)
                              type: 'Box' for continuous, 'Discrete' for discrete
            action_space: Tuple (type, dim, low, high)
            dt: Simulation time step
            max_steps: Maximum steps per episode
            reward_scale: Reward scaling factor
        """
        self.model_parameters = model_parameters
        self.dt = dt
        self.max_steps = max_steps
        self.reward_scale = reward_scale

        # Spaces
        self.observation_space = self._create_space(*observation_space)
        self.action_space = self._create_space(*action_space)

        # Episode tracking
        self.current_step = 0
        self.done = False
        self.info = {}

        # State will be set by reset()
        self.state = None
        self.target_state = None

    def _create_space(
        self,
        space_type: str,
        dim: int,
        low: float,
        high: float
    ) -> Dict[str, Any]:
        """Create space specification.

        Args:
            space_type: 'Box' or 'Discrete'
            dim: Dimension
            low: Lower bound
            high: Upper bound

        Returns:
            Dict: Space specification
        """
        if space_type == 'Box':
            return {
                'type': 'Box',
                'shape': (dim,),
                'low': low,
                'high': high
            }
        elif space_type == 'Discrete':
            return {
                'type': 'Discrete',
                'n': int(high - low + 1)
            }
        else:
            raise ValueError(f"Unknown space type: {space_type}")

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """Reset environment to initial state.

        Args:
            seed: Random seed for reproducibility
            options: Additional options dict

        Returns:
            Tuple[np.ndarray, Dict]: Initial observation and info dict
        """
        if seed is not None:
            np.random.seed(seed)

        # Reset episode tracking
        self.current_step = 0
        self.done = False
        self.info = {}

        # Initialize state (subclass should override)
        self.state = self._get_initial_state()
        self.target_state = self._get_target_state()

        observation = self._get_observation()
        return observation, self.info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one step in the environment.

        Args:
            action: Action to take

        Returns:
            Tuple containing:
                - observation: Next observation
                - reward: Reward value
                - terminated: Whether episode terminated naturally
                - truncated: Whether episode was truncated (max steps)
                - info: Additional information
        """
        # Check if episode is done
        if self.done:
            raise RuntimeError("Environment is done. Call reset() before step().")

        # Apply action and simulate (subclass should override)
        self._apply_action(action)
        self._simulate()

        # Get new observation
        observation = self._get_observation()

        # Compute reward
        reward = self._compute_reward()

        # Check termination conditions
        terminated = self._is_terminated()
        truncated = self.current_step >= self.max_steps

        # Update info
        self.info = self._update_info()

        # Increment step
        self.current_step += 1

        # Set done flag
        self.done = terminated or truncated

        return observation, reward, terminated, truncated, self.info

    def render(self, mode: str = 'human') -> Optional[np.ndarray]:
        """Render the environment.

        Args:
            mode: 'human' for display, 'rgb_array' for array

        Returns:
            np.ndarray or None: Rendered image if mode='rgb_array'
        """
        warnings.warn("render() not implemented. Use MuJoCo viewer instead.")
        return None

    def close(self):
        """Clean up environment resources."""
        pass

    def seed(self, seed: int):
        """Set random seed.

        Args:
            seed: Random seed
        """
        np.random.seed(seed)

    def _get_initial_state(self) -> np.ndarray:
        """Get initial state (subclass should override)."""
        raise NotImplementedError

    def _get_target_state(self) -> np.ndarray:
        """Get target state (subclass should override)."""
        raise NotImplementedError

    def _get_observation(self) -> np.ndarray:
        """Get current observation (subclass should override)."""
        raise NotImplementedError

    def _apply_action(self, action: np.ndarray):
        """Apply action to system (subclass should override)."""
        raise NotImplementedError

    def _simulate(self):
        """Simulate one timestep (subclass should override)."""
        raise NotImplementedError

    def _compute_reward(self) -> float:
        """Compute reward (subclass should override)."""
        raise NotImplementedError

    def _is_terminated(self) -> bool:
        """Check if episode is terminated (subclass should override)."""
        return False

    def _update_info(self) -> Dict:
        """Update info dict (subclass should override)."""
        return {}


class ContinuousActionMixin:
    """Mixin for continuous action spaces."""

    def clip_action(self, action: np.ndarray) -> np.ndarray:
        """Clip action to valid range.

        Args:
            action: Raw action

        Returns:
            np.ndarray: Clipped action
        """
        return np.clip(
            action,
            self.action_space['low'],
            self.action_space['high']
        )


class RewardShapingMixin:
    """Mixin for reward shaping utilities."""

    def quadratic_reward(
        self,
        error: np.ndarray,
        weight: np.ndarray
    ) -> float:
        """Compute quadratic reward.

        Args:
            error: Error vector
            weight: Weight matrix or diagonal

        Returns:
            float: Negative quadratic cost
        """
        return -float(error.T @ weight @ error) * self.reward_scale

    def l2_reward(self, error: np.ndarray, scale: float = 1.0) -> float:
        """Compute L2 norm reward.

        Args:
            error: Error vector
            scale: Scaling factor

        Returns:
            float: Negative L2 norm
        """
        return -np.linalg.norm(error) * scale * self.reward_scale

    def sparse_reward(self, success: bool, success_reward: float = 1.0) -> float:
        """Compute sparse reward.

        Args:
            success: Whether task succeeded
            success_reward: Reward for success

        Returns:
            float: Reward value
        """
        return success_reward if success else 0.0


class ObservationWrapper:
    """Wrapper for observation preprocessing."""

    def __init__(self, env, normalize: bool = True):
        """Initialize observation wrapper.

        Args:
            env: Environment to wrap
            normalize: Whether to normalize observations
        """
        self.env = env
        self.normalize = normalize
        self.obs_mean = 0.0
        self.obs_std = 1.0

    def update_stats(self, obs: np.ndarray):
        """Update normalization statistics.

        Args:
            obs: Observation to update stats with
        """
        self.obs_mean = 0.9 * self.obs_mean + 0.1 * np.mean(obs)
        self.obs_std = 0.9 * self.obs_std + 0.1 * np.std(obs)

    def normalize_observation(self, obs: np.ndarray) -> np.ndarray:
        """Normalize observation.

        Args:
            obs: Raw observation

        Returns:
            np.ndarray: Normalized observation
        """
        return (obs - self.obs_mean) / (self.obs_std + 1e-8)


class ActionNoise:
    """Add noise to actions for exploration."""

    def __init__(self, noise_scale: float = 0.1, noise_type: str = 'gaussian'):
        """Initialize action noise.

        Args:
            noise_scale: Noise magnitude
            noise_type: 'gaussian', 'uniform', or 'ornstein_uhlenbeck'
        """
        self.noise_scale = noise_scale
        self.noise_type = noise_type

        # For Ornstein-Uhlenbeck noise
        self.ou_state = None
        self.ou_theta = 0.15
        self.ou_sigma = 0.2
        self.ou_dt = 0.01

    def add_noise(self, action: np.ndarray) -> np.ndarray:
        """Add noise to action.

        Args:
            action: Clean action

        Returns:
            np.ndarray: Noisy action
        """
        if self.noise_type == 'gaussian':
            noise = np.random.normal(0, self.noise_scale, action.shape)
        elif self.noise_type == 'uniform':
            noise = np.random.uniform(-self.noise_scale, self.noise_scale, action.shape)
        elif self.noise_type == 'ornstein_uhlenbeck':
            if self.ou_state is None:
                self.ou_state = np.zeros_like(action)
            noise = self._ornstein_uhlenbeck_noise(action)
        else:
            raise ValueError(f"Unknown noise type: {self.noise_type}")

        return action + noise

    def _ornstein_uhlenbeck_noise(self, action: np.ndarray) -> np.ndarray:
        """Generate Ornstein-Uhlenbeck noise.

        Args:
            action: Action dimension for noise size

        Returns:
            np.ndarray: Noise sample
        """
        dx = self.ou_theta * (0 - self.ou_state) * self.ou_dt + \
             self.ou_sigma * np.sqrt(self.ou_dt) * np.random.randn(*self.ou_state.shape)
        self.ou_state += dx
        return self.noise_scale * self.ou_state

    def reset(self):
        """Reset noise state."""
        self.ou_state = None
