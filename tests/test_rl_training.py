"""Unit tests for RL training."""

import numpy as np
import pytest
import sys
import os

# Add examples directory to path for RL imports
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'examples', 'rl'))

from spacedyn.rl.environments import AttitudeControlEnv


class TestRLTrainingBasics:
    """Basic tests for RL training components."""

    def test_environment_creation(self):
        """Test RL environment creation."""
        env = AttitudeControlEnv(
            max_torque=1.0,
            max_angular_velocity=1.0,
            dt=0.01,
            max_steps=100
        )

        assert env.max_steps == 100
        assert env.dt == 0.01

    def test_random_policy(self):
        """Test random policy interaction."""
        env = AttitudeControlEnv(max_steps=50)

        obs, info = env.reset()
        total_reward = 0
        steps = 0

        for _ in range(100):
            action = np.random.uniform(-1.0, 1.0, 3)
            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            steps += 1

            if terminated or truncated:
                break

        assert steps > 0
        assert total_reward != 0

    def test_episode_execution(self):
        """Test complete episode execution."""
        env = AttitudeControlEnv(max_steps=10)

        obs, info = env.reset()
        episode_complete = False

        for _ in range(100):
            action = np.random.uniform(-1.0, 1.0, 3)
            obs, reward, terminated, truncated, info = env.step(action)

            if terminated or truncated:
                episode_complete = True
                break

        assert episode_complete

    def test_observation_consistency(self):
        """Test observation consistency across steps."""
        env = AttitudeControlEnv()

        obs1, _ = env.reset()
        action = np.zeros(3)
        obs2, _, _, _, _ = env.step(action)

        # Observation shape should be consistent
        assert len(obs1) == len(obs2)

    def test_reward_range(self):
        """Test that rewards are finite."""
        env = AttitudeControlEnv(max_steps=50)

        obs, info = env.reset()
        rewards = []

        for _ in range(100):
            action = np.random.uniform(-1.0, 1.0, 3)
            obs, reward, terminated, truncated, info = env.step(action)
            rewards.append(reward)

            if terminated or truncated:
                break

        rewards = np.array(rewards)
        assert np.all(np.isfinite(rewards))


class TestPolicyNetworks:
    """Tests for policy network structures."""

    def test_simple_policy_forward(self):
        """Test simple policy forward pass."""
        try:
            import torch

            class SimplePolicy(torch.nn.Module):
                def __init__(self, state_dim, action_dim):
                    super().__init__()
                    self.net = torch.nn.Linear(state_dim, action_dim)

                def forward(self, state):
                    return torch.tanh(self.net(state))

            policy = SimplePolicy(state_dim=11, action_dim=3)
            state = torch.randn(1, 11)
            action = policy(state)

            assert action.shape == (1, 3)
            assert torch.all(action >= -1) and torch.all(action <= 1)

        except ImportError:
            pytest.skip("PyTorch not available")


class TestReplayBuffer:
    """Tests for replay buffer."""

    def test_buffer_init(self):
        """Test buffer initialization."""
        from collections import deque
        buffer = deque(maxlen=1000)

        assert buffer.maxlen == 1000

    def test_buffer_add(self):
        """Test adding to buffer."""
        from collections import deque
        buffer = deque(maxlen=10)

        for i in range(5):
            buffer.append((np.zeros(11), np.zeros(3), 0.0, np.zeros(11), False))

        assert len(buffer) == 5

    def test_buffer_sample(self):
        """Test sampling from buffer."""
        from collections import deque
        import random

        buffer = deque(maxlen=100)

        for _ in range(50):
            buffer.append((np.zeros(11), np.zeros(3), 0.0, np.zeros(11), False))

        # Sample batch
        batch = random.sample(buffer, 10)
        assert len(batch) == 10

    def test_buffer_overflow(self):
        """Test buffer overflow (maxlen)."""
        from collections import deque
        buffer = deque(maxlen=10)

        for _ in range(20):
            buffer.append((np.zeros(11), np.zeros(3), 0.0, np.zeros(11), False))

        # Buffer should only hold last 10
        assert len(buffer) == 10


class TestTrainingMetrics:
    """Tests for training metrics and evaluation."""

    def test_reward_accumulation(self):
        """Test reward accumulation over episode."""
        env = AttitudeControlEnv(max_steps=100)

        obs, info = env.reset()
        rewards = []

        for _ in range(env.max_steps):
            action = np.random.uniform(-1.0, 1.0, 3)
            obs, reward, terminated, truncated, info = env.step(action)
            rewards.append(reward)

            if terminated or truncated:
                break

        # Check all rewards are valid
        assert len(rewards) > 0
        assert np.all(np.isfinite(rewards))

    def test_episode_length_tracking(self):
        """Test episode length tracking."""
        env = AttitudeControlEnv(max_steps=100)

        episode_lengths = []

        for _ in range(10):
            obs, info = env.reset()
            length = 0

            for _ in range(env.max_steps):
                action = np.random.uniform(-1.0, 1.0, 3)
                obs, reward, terminated, truncated, info = env.step(action)
                length += 1

                if terminated or truncated:
                    break

            episode_lengths.append(length)

        # Check episode lengths are valid
        assert len(episode_lengths) == 10
        assert all(l > 0 for l in episode_lengths)
        assert all(l <= 100 for l in episode_lengths)

    def test_success_rate_tracking(self):
        """Test success rate tracking."""
        env = AttitudeControlEnv(
            max_steps=100,
            target_distance_threshold=1.0  # Easy threshold
        )

        successes = 0
        total_episodes = 10

        for _ in range(total_episodes):
            obs, info = env.reset()

            for _ in range(env.max_steps):
                action = np.random.uniform(-1.0, 1.0, 3)
                obs, reward, terminated, truncated, info = env.step(action)

                if terminated or truncated:
                    if info.get('is_success', False):
                        successes += 1
                    break

        success_rate = successes / total_episodes
        assert 0 <= success_rate <= 1


class TestTrainingLoop:
    """Tests for basic training loop structure."""

    def test_training_step(self):
        """Test single training step structure."""
        env = AttitudeControlEnv(max_steps=10)

        obs, info = env.reset()
        action = np.random.uniform(-1.0, 1.0, 3)
        next_obs, reward, terminated, truncated, info = env.step(action)

        # All components should be present
        assert obs is not None
        assert action is not None
        assert next_obs is not None
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_multi_episode_training(self):
        """Test multi-episode training."""
        env = AttitudeControlEnv(max_steps=10)

        episode_rewards = []
        num_episodes = 5

        for _ in range(num_episodes):
            obs, info = env.reset()
            episode_reward = 0

            for _ in range(env.max_steps):
                action = np.random.uniform(-1.0, 1.0, 3)
                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward

                if terminated or truncated:
                    break

            episode_rewards.append(episode_reward)

        assert len(episode_rewards) == num_episodes

    def test_training_with_evaluation(self):
        """Test training with evaluation phases."""
        env = AttitudeControlEnv(max_steps=10)

        # Training phase
        obs, info = env.reset()
        for _ in range(env.max_steps):
            action = np.random.uniform(-1.0, 1.0, 3)
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break

        # Evaluation phase (no exploration)
        obs, info = env.reset()
        eval_reward = 0
        for _ in range(env.max_steps):
            action = np.random.uniform(-1.0, 1.0, 3)
            obs, reward, terminated, truncated, info = env.step(action)
            eval_reward += reward
            if terminated or truncated:
                break

        assert eval_reward is not None


class TestModelSaveLoad:
    """Tests for model saving and loading."""

    def test_model_save(self):
        """Test model saving structure."""
        try:
            import torch

            class SimpleModel(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.layer = torch.nn.Linear(10, 3)

                def forward(self, x):
                    return self.layer(x)

            model = SimpleModel()
            state_dict = model.state_dict()

            assert isinstance(state_dict, dict)
            assert 'layer.weight' in state_dict
            assert 'layer.bias' in state_dict

        except ImportError:
            pytest.skip("PyTorch not available")

    def test_model_load(self):
        """Test model loading structure."""
        try:
            import torch
            import tempfile
            import os

            class SimpleModel(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.layer = torch.nn.Linear(10, 3)

                def forward(self, x):
                    return self.layer(x)

            model1 = SimpleModel()
            model2 = SimpleModel()

            # Save model1
            with tempfile.TemporaryDirectory() as tmpdir:
                filepath = os.path.join(tmpdir, "model.pt")
                torch.save(model1.state_dict(), filepath)

                # Load into model2
                model2.load_state_dict(torch.load(filepath))

                # Check weights match
                assert torch.allclose(model1.layer.weight, model2.layer.weight)

        except ImportError:
            pytest.skip("PyTorch not available")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
