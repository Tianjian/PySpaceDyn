"""
Example RL 03: SAC Grasping

Demonstrates Soft Actor-Critic (SAC) for robotic grasping using PyTorch.

To run with venv:
    source venv/bin/activate
    pip install torch gymnasium
    python examples/rl/03_sac_grasping.py

Note: This is a simplified SAC implementation for demonstration.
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

from spacedyn.rl.environments import GraspingEnv


class Actor(nn.Module):
    """SAC Actor network (policy)."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dims: list = [64, 64]):
        super(Actor, self).__init__()

        layers = []
        prev_dim = state_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, action_dim * 2))  # Mean and log_std

        self.network = nn.Sequential(*layers)

        # Action limit
        self.action_limit = 1.0

    def forward(self, state):
        """Forward pass.

        Args:
            state: State tensor

        Returns:
            Action distribution parameters (mean, log_std)
        """
        x = self.network(state)
        mean, log_std = torch.chunk(x, 2, dim=-1)
        log_std = torch.clamp(log_std, -20, 2)

        return mean, log_std

    def sample(self, state):
        """Sample action from policy.

        Args:
            state: State tensor

        Returns:
            action, log_prob
        """
        mean, log_std = self.forward(state)
        std = torch.exp(log_std)
        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)

        # Tanh squash
        action = torch.tanh(action) * self.action_limit
        log_prob = log_prob - torch.log(1 - action**2 + 1e-6).sum(dim=-1, keepdim=True)

        return action, log_prob


class Critic(nn.Module):
    """SAC Critic network (Q-function)."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dims: list = [64, 64]):
        super(Critic, self).__init__()

        layers = []
        prev_dim = state_dim + action_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, state, action):
        """Forward pass.

        Args:
            state: State tensor
            action: Action tensor

        Returns:
            Q-value
        """
        x = torch.cat([state, action], dim=-1)
        return self.network(x)


class SACAgent:
    """SAC Agent for continuous control.

    Implements Soft Actor-Critic with automatic entropy tuning.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        target_entropy: Optional[float] = None,
        alpha: float = 0.2
    ):
        """Initialize SAC agent.

        Args:
            state_dim: State dimension
            action_dim: Action dimension
            learning_rate: Learning rate
            gamma: Discount factor
            tau: Soft update coefficient
            target_entropy: Target entropy (auto if None)
            alpha: Initial temperature parameter
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha

        # Networks
        self.actor = Actor(state_dim, action_dim)
        self.critic1 = Critic(state_dim, action_dim)
        self.critic2 = Critic(state_dim, action_dim)
        self.target_critic1 = Critic(state_dim, action_dim)
        self.target_critic2 = Critic(state_dim, action_dim)

        # Copy to targets
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic1_optimizer = optim.Adam(self.critic1.parameters(), lr=learning_rate)
        self.critic2_optimizer = optim.Adam(self.critic2.parameters(), lr=learning_rate)

        # Automatic entropy tuning
        if target_entropy is None:
            self.target_entropy = -action_dim
        else:
            self.target_entropy = target_entropy

        self.log_alpha = torch.zeros(1, requires_grad=True)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=learning_rate)

    def select_action(self, state, eval_mode: bool = False):
        """Select action.

        Args:
            state: State
            eval_mode: If True, use deterministic action

        Returns:
            Action
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0)

        if eval_mode:
            with torch.no_grad():
                mean, _ = self.actor(state_tensor)
                action = torch.tanh(mean).squeeze(0).numpy()
        else:
            with torch.no_grad():
                action, _ = self.actor.sample(state_tensor)
                action = action.squeeze(0).numpy()

        return action

    def update_critic(self, states, actions, rewards, next_states, dones):
        """Update critic networks.

        Returns:
            Critic loss
        """
        with torch.no_grad():
            # Sample actions for next states
            next_actions, next_log_probs = self.actor.sample(next_states)

            # Target Q-values
            target_q1 = self.target_critic1(next_states, next_actions)
            target_q2 = self.target_critic2(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_probs

            # TD target
            target_q = rewards + self.gamma * (1 - dones) * target_q

        # Current Q-values
        current_q1 = self.critic1(states, actions)
        current_q2 = self.critic2(states, actions)

        # Critic loss
        critic_loss = nn.MSELoss()(current_q1, target_q) + nn.MSELoss()(current_q2, target_q)

        # Optimize
        self.critic1_optimizer.zero_grad()
        self.critic2_optimizer.zero_grad()
        critic_loss.backward()
        self.critic1_optimizer.step()
        self.critic2_optimizer.step()

        return critic_loss.item()

    def update_actor(self, states):
        """Update actor network.

        Returns:
            Actor loss
        """
        # Sample actions
        actions, log_probs = self.actor.sample(states)

        # Q-values
        q1 = self.critic1(states, actions)
        q2 = self.critic2(states, actions)
        q = torch.min(q1, q2)

        # Actor loss
        actor_loss = (self.alpha * log_probs - q).mean()

        # Optimize
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Update temperature
        alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        self.alpha = self.log_alpha.exp().item()

        return actor_loss.item()

    def soft_update(self):
        """Soft update target networks."""
        for target, source in [
            (self.target_critic1, self.critic1),
            (self.target_critic2, self.critic2)
        ]:
            for target_param, source_param in zip(target.parameters(), source.parameters()):
                target_param.data.copy_(
                    self.tau * source_param.data + (1 - self.tau) * target_param.data
                )

    def save(self, filepath: str):
        """Save model."""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic1': self.critic1.state_dict(),
            'critic2': self.critic2.state_dict(),
            'log_alpha': self.log_alpha,
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic1_optimizer': self.critic1_optimizer.state_dict(),
            'critic2_optimizer': self.critic2_optimizer.state_dict(),
            'alpha_optimizer': self.alpha_optimizer.state_dict(),
        }, filepath)

    def load(self, filepath: str):
        """Load model."""
        checkpoint = torch.load(filepath)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic1.load_state_dict(checkpoint['critic1'])
        self.critic2.load_state_dict(checkpoint['critic2'])
        self.log_alpha = checkpoint['log_alpha']
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic1_optimizer.load_state_dict(checkpoint['critic1_optimizer'])
        self.critic2_optimizer.load_state_dict(checkpoint['critic2_optimizer'])
        self.alpha_optimizer.load_state_dict(checkpoint['alpha_optimizer'])


def train_sac(env, num_episodes=200, batch_size=64):
    """Train SAC agent."""
    print("=" * 60)
    print("SAC Training for Grasping")
    print("=" * 60)

    obs, _ = env.reset()
    state_dim = len(obs)
    action_dim = env.action_space['shape'][0]

    print(f"\nEnvironment info:")
    print(f"  State dimension: {state_dim}")
    print(f"  Action dimension: {action_dim}")

    agent = SACAgent(state_dim, action_dim)

    # Replay buffer
    from collections import deque
    replay_buffer = deque(maxlen=100000)

    episode_rewards = []

    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0

        for step in range(env.max_steps):
            # Select action
            action = agent.select_action(state)

            # Take action
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Store
            replay_buffer.append((state, action, reward, next_state, done))

            state = next_state
            episode_reward += reward

            # Train
            if len(replay_buffer) > batch_size:
                batch = np.random.choice(len(replay_buffer), batch_size, replace=False)
                batch_data = [replay_buffer[i] for i in batch]

                states = torch.FloatTensor(np.array([e[0] for e in batch_data]))
                actions = torch.FloatTensor(np.array([e[1] for e in batch_data]))
                rewards = torch.FloatTensor(np.array([e[2] for e in batch_data])).unsqueeze(1)
                next_states = torch.FloatTensor(np.array([e[3] for e in batch_data]))
                dones = torch.FloatTensor(np.array([e[4] for e in batch_data])).unsqueeze(1)

                agent.update_critic(states, actions, rewards, next_states, dones)
                agent.update_actor(states)
                agent.soft_update()

            if done:
                break

        episode_rewards.append(episode_reward)

        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            print(f"Episode {episode+1}/{num_episodes} | Avg Reward: {avg_reward:.2f} | Alpha: {agent.alpha:.3f}")

    # Save model
    model_path = "/home/toby/Code/PySpaceDyn/examples/rl/sac_grasping.pt"
    agent.save(model_path)
    print(f"\nModel saved to: {model_path}")

    return agent, episode_rewards


def main():
    """Main training and evaluation pipeline."""
    print("=" * 60)
    print("SAC Grasping Example")
    print("=" * 60)
    print("\nNote: Make sure to activate venv and install dependencies:")
    print("  source venv/bin/activate")
    print("  pip install torch gymnasium")
    print()

    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
    except ImportError:
        print("Error: PyTorch not found.")
        return

    # Create environment
    env = GraspingEnv(
        max_position_change=0.1,
        dt=0.01,
        max_steps=200,
        reward_type='distance',
        grasp_distance_threshold=0.05
    )

    # Train (short training)
    print("\nTraining SAC agent (short training for demonstration)...")
    agent, rewards = train_sac(env, num_episodes=50, batch_size=32)

    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
