"""
Example RL 02: PPO Trajectory Tracking

Demonstrates Proximal Policy Optimization (PPO) for trajectory tracking using PyTorch.

To run with venv:
    source venv/bin/activate
    pip install torch gymnasium
    python examples/rl/02_ppo_trajectory.py
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spacedyn import ModelParameters
from spacedyn.rl.environments import TrajectoryTrackingEnv


class ActorCritic(nn.Module):
    """Actor-Critic network for PPO.

    Actor: Policy network (mean and std for Gaussian policy)
    Critic: Value network
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dims: list = [64, 64]):
        super(ActorCritic, self).__init__()

        # Shared layers
        self.shared_layers = nn.ModuleList()
        prev_dim = state_dim
        for hidden_dim in hidden_dims:
            self.shared_layers.append(nn.Linear(prev_dim, hidden_dim))
            self.shared_layers.append(nn.Tanh())
            prev_dim = hidden_dim

        # Actor head (policy)
        self.actor_mean = nn.Linear(prev_dim, action_dim)
        self.actor_std = nn.Parameter(torch.ones(action_dim) * 0.5)

        # Critic head (value)
        self.critic = nn.Linear(prev_dim, 1)

    def forward(self, state):
        """Forward pass.

        Args:
            state: State tensor

        Returns:
            Distribution, value
        """
        x = state
        for layer in self.shared_layers:
            x = layer(x)

        # Actor
        action_mean = torch.tanh(self.actor_mean(x))  # Clip to [-1, 1]
        action_std = torch.exp(self.actor_std)
        dist = Normal(action_mean, action_std)

        # Critic
        value = self.critic(x)

        return dist, value

    def get_action(self, state, deterministic: bool = False):
        """Get action from policy.

        Args:
            state: State tensor
            deterministic: If True, use mean action

        Returns:
            action, log_prob, value
        """
        dist, value = self.forward(state)

        if deterministic:
            action = dist.mean
        else:
            action = dist.sample()

        log_prob = dist.log_prob(action).sum(dim=-1)

        return action, log_prob, value

    def evaluate_actions(self, states, actions):
        """Evaluate actions for PPO update.

        Args:
            states: States tensor
            actions: Actions tensor

        Returns:
            log_probs, values, entropy
        """
        dist, values = self.forward(states)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().mean(dim=-1)

        return log_probs, values.squeeze(-1), entropy


class PPOAgent:
    """PPO Agent for continuous control.

    Implements Proximal Policy Optimization with clipped objective.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5
    ):
        """Initialize PPO agent.

        Args:
            state_dim: State dimension
            action_dim: Action dimension
            learning_rate: Learning rate
            gamma: Discount factor
            gae_lambda: GAE parameter
            clip_epsilon: PPO clipping parameter
            entropy_coef: Entropy coefficient
            value_coef: Value loss coefficient
            max_grad_norm: Maximum gradient norm
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm

        # Actor-Critic network
        self.actor_critic = ActorCritic(state_dim, action_dim)
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=learning_rate)

    def collect_rollout(
        self,
        env,
        rollout_length: int = 2048
    ):
        """Collect rollout of experience.

        Args:
            env: Environment
            rollout_length: Number of timesteps to collect

        Returns:
            Rollout data dict
        """
        states = []
        actions = []
        log_probs = []
        values = []
        rewards = []
        dones = []

        state, _ = env.reset()

        for _ in range(rollout_length):
            state_tensor = torch.FloatTensor(state).unsqueeze(0)

            with torch.no_grad():
                action, log_prob, value = self.actor_critic.get_action(state_tensor)

            # Take action
            next_state, reward, terminated, truncated, info = env.step(action.numpy())
            done = terminated or truncated

            # Store
            states.append(state)
            actions.append(action.numpy())
            log_probs.append(log_prob.numpy())
            values.append(value.numpy())
            rewards.append(reward)
            dones.append(done)

            state = next_state

            if done:
                state, _ = env.reset()

        return {
            'states': np.array(states),
            'actions': np.array(actions),
            'log_probs': np.array(log_probs),
            'values': np.array(values),
            'rewards': np.array(rewards),
            'dones': np.array(dones)
        }

    def compute_advantages(self, rewards, values, dones):
        """Compute GAE advantages.

        Args:
            rewards: Reward array
            values: Value array
            dones: Done flags

        Returns:
            advantages, returns
        """
        advantages = np.zeros_like(rewards)
        returns = np.zeros_like(rewards)

        last_gae = 0
        last_value = 0

        # Compute backwards
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
                next_non_terminal = 1.0 - dones[t]
            else:
                next_value = values[t + 1]
                next_non_terminal = 1.0 - dones[t]

            delta = rewards[t] + self.gamma * next_value * next_non_terminal - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae

            advantages[t] = last_gae
            returns[t] = last_gae + values[t]

        return advantages, returns

    def update(self, rollout, num_epochs: int = 10, mini_batch_size: int = 64):
        """Update policy and value networks.

        Args:
            rollout: Collected rollout data
            num_epochs: Number of update epochs
            mini_batch_size: Mini-batch size

        Returns:
            Average loss
        """
        states = rollout['states']
        actions = rollout['actions']
        old_log_probs = rollout['log_probs']
        old_values = rollout['values']
        rewards = rollout['rewards']
        dones = rollout['dones']

        # Compute advantages
        advantages, returns = self.compute_advantages(rewards, old_values, dones)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Convert to tensors
        states_tensor = torch.FloatTensor(states)
        actions_tensor = torch.FloatTensor(actions)
        old_log_probs_tensor = torch.FloatTensor(old_log_probs)
        old_values_tensor = torch.FloatTensor(old_values)
        advantages_tensor = torch.FloatTensor(advantages)
        returns_tensor = torch.FloatTensor(returns)

        # Update
        total_loss = 0
        num_updates = 0

        for epoch in range(num_epochs):
            # Shuffle
            indices = np.arange(len(states))
            np.random.shuffle(indices)

            for start in range(0, len(states), mini_batch_size):
                end = start + mini_batch_size
                batch_indices = indices[start:end]

                # Get batch
                batch_states = states_tensor[batch_indices]
                batch_actions = actions_tensor[batch_indices]
                batch_old_log_probs = old_log_probs_tensor[batch_indices]
                batch_old_values = old_values_tensor[batch_indices]
                batch_advantages = advantages_tensor[batch_indices]
                batch_returns = returns_tensor[batch_indices]

                # Evaluate actions
                log_probs, values, entropy = self.actor_critic.evaluate_actions(
                    batch_states, batch_actions
                )

                # Ratio
                ratio = torch.exp(log_probs - batch_old_log_probs)

                # PPO loss (clipped objective)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = nn.MSELoss()(values, batch_returns)

                # Total loss
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_loss += loss.item()
                num_updates += 1

        return total_loss / num_updates

    def save(self, filepath: str):
        """Save model.

        Args:
            filepath: Path to save model
        """
        torch.save({
            'actor_critic': self.actor_critic.state_dict(),
            'optimizer': self.optimizer.state_dict()
        }, filepath)

    def load(self, filepath: str):
        """Load model.

        Args:
            filepath: Path to load model from
        """
        checkpoint = torch.load(filepath)
        self.actor_critic.load_state_dict(checkpoint['actor_critic'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])


def train_ppo(
    env,
    num_updates: int = 100,
    rollout_length: int = 2048,
    update_epochs: int = 10,
    mini_batch_size: int = 64
):
    """Train PPO agent.

    Args:
        env: Environment
        num_updates: Number of PPO updates
        rollout_length: Rollout length
        update_epochs: Number of update epochs per rollout
        mini_batch_size: Mini-batch size

    Returns:
        Trained agent and training metrics
    """
    print("=" * 60)
    print("PPO Training for Trajectory Tracking")
    print("=" * 60)

    # Get state and action dimensions
    obs, _ = env.reset()
    state_dim = len(obs)
    action_dim = env.action_space['shape'][0]

    print(f"\nEnvironment info:")
    print(f"  State dimension: {state_dim}")
    print(f"  Action dimension: {action_dim}")

    # Create agent
    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        entropy_coef=0.01,
        value_coef=0.5
    )

    # Training metrics
    episode_rewards = []

    print(f"\nStarting training for {num_updates} updates...")
    print(f"  Rollout length: {rollout_length}")
    print(f"  Update epochs: {update_epochs}")

    for update in range(num_updates):
        # Collect rollout
        rollout = agent.collect_rollout(env, rollout_length)

        # Update
        loss = agent.update(rollout, update_epochs, mini_batch_size)

        # Compute average reward
        avg_reward = np.mean(rollout['rewards'])
        episode_rewards.append(avg_reward)

        # Print progress
        if (update + 1) % 10 == 0:
            avg_100_reward = np.mean(episode_rewards[-10:])
            print(f"Update {update+1}/{num_updates} | "
                  f"Avg Reward: {avg_100_reward:.2f} | "
                  f"Loss: {loss:.4f}")

    print("\nTraining complete!")

    # Save model
    model_path = "/home/toby/Code/PySpaceDyn/examples/rl/ppo_trajectory.pt"
    agent.save(model_path)
    print(f"Model saved to: {model_path}")

    return agent, episode_rewards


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

    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0

        for step in range(env.max_steps):
            state_tensor = torch.FloatTensor(state).unsqueeze(0)

            with torch.no_grad():
                action, _, _ = agent.actor_critic.get_action(state_tensor, deterministic=True)

            next_state, reward, terminated, truncated, info = env.step(action.numpy())
            done = terminated or truncated

            state = next_state
            episode_reward += reward

            if done:
                break

        eval_rewards.append(episode_reward)

    print(f"\nEvaluation Results ({num_episodes} episodes):")
    print(f"  Average reward: {np.mean(eval_rewards):.2f} ± {np.std(eval_rewards):.2f}")

    return eval_rewards


def main():
    """Main training and evaluation pipeline."""
    print("=" * 60)
    print("PPO Trajectory Tracking Example")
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
    env = TrajectoryTrackingEnv(
        num_joints=2,
        max_torque=10.0,
        max_velocity=2.0,
        dt=0.01,
        max_steps=500,
        reward_type='quadratic',
        trajectory_type='sinusoidal',
        success_threshold=0.05
    )

    # Train agent (short training for demonstration)
    print("\nTraining PPO agent (short training for demonstration)...")
    agent, rewards = train_ppo(
        env,
        num_updates=20,  # Reduced for demonstration
        rollout_length=1024,
        update_epochs=10,
        mini_batch_size=64
    )

    # Evaluate agent
    eval_rewards = evaluate_agent(env, agent, num_episodes=5)

    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
