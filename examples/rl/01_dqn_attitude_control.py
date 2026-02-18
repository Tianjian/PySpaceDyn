"""
Example RL 01: DQN Attitude Control

Demonstrates Deep Q-Network (DQN) for spacecraft attitude control using PyTorch.

To run with venv:
    source venv/bin/activate
    pip install torch gymnasium
    python examples/rl/01_dqn_attitude_control.py
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spacedyn import ModelParameters
from spacedyn.rl.environments import AttitudeControlEnv


class DQN(nn.Module):
    """Deep Q-Network for attitude control.

    Args:
        state_dim: Dimension of state space
        action_dim: Dimension of action space
        hidden_dims: List of hidden layer dimensions
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dims: list = [128, 128]):
        super(DQN, self).__init__()

        layers = []
        prev_dim = state_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, action_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, state):
        """Forward pass.

        Args:
            state: State tensor

        Returns:
            Q-values for each action
        """
        return self.network(state)


class ReplayBuffer:
    """Experience replay buffer for DQN.

    Stores transitions (state, action, reward, next_state, done)
    """

    def __init__(self, capacity: int = 10000):
        """Initialize replay buffer.

        Args:
            capacity: Maximum buffer size
        """
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """Add transition to buffer.

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Episode done flag
        """
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        """Sample random batch from buffer.

        Args:
            batch_size: Batch size

        Returns:
            Tuple of (states, actions, rewards, next_states, dones)
        """
        batch = random.sample(self.buffer, batch_size)

        states = torch.FloatTensor(np.array([e[0] for e in batch]))
        actions = torch.LongTensor(np.array([e[1] for e in batch]))
        rewards = torch.FloatTensor(np.array([e[2] for e in batch]))
        next_states = torch.FloatTensor(np.array([e[3] for e in batch]))
        dones = torch.FloatTensor(np.array([e[4] for e in batch]))

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """DQN Agent for attitude control.

    Implements Deep Q-Learning with experience replay and target network.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        learning_rate: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        target_update_freq: int = 100,
        batch_size: int = 64,
        buffer_capacity: int = 10000
    ):
        """Initialize DQN agent.

        Args:
            state_dim: State dimension
            action_dim: Action dimension
            learning_rate: Learning rate for optimizer
            gamma: Discount factor
            epsilon_start: Initial exploration rate
            epsilon_end: Final exploration rate
            epsilon_decay: Epsilon decay rate
            target_update_freq: Target network update frequency
            batch_size: Training batch size
            buffer_capacity: Replay buffer capacity
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update_freq = target_update_freq
        self.batch_size = batch_size

        # Networks
        self.q_network = DQN(state_dim, action_dim)
        self.target_network = DQN(state_dim, action_dim)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)

        # Replay buffer
        self.replay_buffer = ReplayBuffer(buffer_capacity)

        # Training step counter
        self.step_count = 0

    def select_action(self, state: np.ndarray, eval_mode: bool = False) -> np.ndarray:
        """Select action using epsilon-greedy policy.

        Args:
            state: Current state
            eval_mode: If True, use greedy policy only

        Returns:
            Action (continuous, discretized)
        """
        if not eval_mode and random.random() < self.epsilon:
            # Exploration: random action
            action = np.random.uniform(-1.0, 1.0, self.action_dim)
        else:
            # Exploitation: greedy action
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                q_values = self.q_network(state_tensor)

                # For continuous action, use discretization
                # Discretize action space to 11 points [-1, -0.8, ..., 0.8, 1]
                action_indices = q_values.argmax(dim=1)
                action_values = (action_indices - 5) / 5.0
                action = action_values.numpy()

        return action

    def train_step(self):
        """Perform one training step.

        Returns:
            loss value
        """
        if len(self.replay_buffer) < self.batch_size:
            return None

        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        # Current Q-values
        current_q_values = self.q_network(states)

        # Discretize actions for indexing
        action_indices = (actions * 5 + 5).long().squeeze()
        action_indices = torch.clamp(action_indices, 0, 10)

        # Gather Q-values for taken actions
        q_values = current_q_values.gather(1, action_indices.unsqueeze(1))

        # Next Q-values from target network
        with torch.no_grad():
            next_q_values = self.target_network(next_states)
            max_next_q_values = next_q_values.max(1)[0]
            target_q_values = rewards + self.gamma * max_next_q_values * (1 - dones)

        # Compute loss
        loss = nn.MSELoss()(q_values.squeeze(), target_q_values)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Update target network
        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        return loss.item()

    def save(self, filepath: str):
        """Save model.

        Args:
            filepath: Path to save model
        """
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon
        }, filepath)

    def load(self, filepath: str):
        """Load model.

        Args:
            filepath: Path to load model from
        """
        checkpoint = torch.load(filepath)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']


def train_dqn(
    env: AttitudeControlEnv,
    num_episodes: int = 500,
    max_steps_per_episode: int = 500
):
    """Train DQN agent.

    Args:
        env: Attitude control environment
        num_episodes: Number of training episodes
        max_steps_per_episode: Maximum steps per episode

    Returns:
        Trained agent and training metrics
    """
    print("=" * 60)
    print("DQN Training for Attitude Control")
    print("=" * 60)

    # Get state and action dimensions
    obs, _ = env.reset()
    state_dim = len(obs)
    action_dim = env.action_space['shape'][0]

    print(f"\nEnvironment info:")
    print(f"  State dimension: {state_dim}")
    print(f"  Action dimension: {action_dim}")

    # Create agent
    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        learning_rate=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        target_update_freq=100,
        batch_size=64,
        buffer_capacity=10000
    )

    # Training metrics
    episode_rewards = []
    episode_lengths = []
    episode_success_rates = []

    print(f"\nStarting training for {num_episodes} episodes...")

    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        success_count = 0

        for step in range(max_steps_per_episode):
            # Select and take action
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Store transition
            agent.replay_buffer.push(state, action, reward, next_state, done)

            # Train
            if len(agent.replay_buffer) > agent.batch_size:
                loss = agent.train_step()

            # Update
            state = next_state
            episode_reward += reward

            if done:
                if info.get('is_success', False):
                    success_count += 1
                break

        # Record metrics
        episode_rewards.append(episode_reward)
        episode_lengths.append(step + 1)
        episode_success_rates.append(success_count)

        # Print progress
        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            avg_length = np.mean(episode_lengths[-50:])
            success_rate = np.mean(episode_success_rates[-50:])
            print(f"Episode {episode+1}/{num_episodes} | "
                  f"Avg Reward: {avg_reward:.2f} | "
                  f"Avg Length: {avg_length:.1f} | "
                  f"Success Rate: {success_rate:.2%} | "
                  f"Epsilon: {agent.epsilon:.3f}")

    print("\nTraining complete!")

    # Save model
    model_path = "/home/toby/Code/PySpaceDyn/examples/rl/dqn_attitude_control.pt"
    agent.save(model_path)
    print(f"Model saved to: {model_path}")

    return agent, episode_rewards, episode_lengths, episode_success_rates


def evaluate_agent(env, agent, num_episodes=10):
    """Evaluate trained agent.

    Args:
        env: Environment
        agent: Trained agent
        num_episodes: Number of evaluation episodes

    Returns:
        Evaluation metrics
    """
    print("\n" + "=" * 60)
    print("Evaluating Trained Agent")
    print("=" * 60)

    eval_rewards = []
    eval_successes = []

    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0

        for step in range(env.max_steps):
            action = agent.select_action(state, eval_mode=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            state = next_state
            episode_reward += reward

            if done:
                break

        eval_rewards.append(episode_reward)
        eval_successes.append(info.get('is_success', False))

    print(f"\nEvaluation Results ({num_episodes} episodes):")
    print(f"  Average reward: {np.mean(eval_rewards):.2f} ± {np.std(eval_rewards):.2f}")
    print(f"  Success rate: {np.mean(eval_successes):.2%}")

    return eval_rewards, eval_successes


def main():
    """Main training and evaluation pipeline."""
    print("=" * 60)
    print("DQN Attitude Control Example")
    print("=" * 60)
    print("\nNote: Make sure to activate venv and install dependencies:")
    print("  source venv/bin/activate")
    print("  pip install torch gymnasium")
    print()

    # Check for PyTorch
    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
    except ImportError:
        print("Error: PyTorch not found. Install with: pip install torch")
        return

    # Create environment
    env = AttitudeControlEnv(
        max_torque=1.0,
        max_angular_velocity=1.0,
        dt=0.01,
        max_steps=500,
        reward_type='quadratic',
        target_distance_threshold=0.1
    )

    # Train agent (short training for demonstration)
    print("\nTraining DQN agent (short training for demonstration)...")
    agent, rewards, lengths, successes = train_dqn(
        env,
        num_episodes=100,  # Reduced for demonstration
        max_steps_per_episode=500
    )

    # Evaluate agent
    eval_rewards, eval_successes = evaluate_agent(env, agent, num_episodes=10)

    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
