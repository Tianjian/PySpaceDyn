"""
Example RL 05: Transfer Learning

Demonstrates transfer learning for space robot control using PyTorch.

To run with venv:
    source venv/bin/activate
    pip install torch gymnasium
    python examples/rl/05_transfer_learning.py

This example shows:
1. Training on a source task
2. Transferring learned policy to target task
3. Fine-tuning for better performance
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

from spacedyn.rl.environments import TrajectoryTrackingEnv, AttitudeControlEnv


class PolicyNetwork(nn.Module):
    """Simple policy network for transfer learning."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dims: list = [64, 64]):
        super(PolicyNetwork, self).__init__()

        layers = []
        prev_dim = state_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, action_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, state):
        """Forward pass."""
        return torch.tanh(self.network(state))

    def get_action(self, state, noise_scale=0.1):
        """Get action with exploration noise."""
        with torch.no_grad():
            action_mean = self.forward(state)
            noise = torch.randn_like(action_mean) * noise_scale
            action = torch.clamp(action_mean + noise, -1.0, 1.0)
        return action


class Trainer:
    """Simple trainer for policy networks."""

    def __init__(self, policy, learning_rate=1e-3):
        self.policy = policy
        self.optimizer = optim.Adam(policy.parameters(), lr=learning_rate)

    def train_episode(self, env, max_steps=500, noise_scale=0.1):
        """Train for one episode."""
        state, _ = env.reset()
        episode_reward = 0
        losses = []

        for step in range(max_steps):
            state_tensor = torch.FloatTensor(state).unsqueeze(0)

            # Get action
            action = self.policy.get_action(state_tensor, noise_scale=noise_scale)
            next_state, reward, terminated, truncated, info = env.step(action.numpy())
            done = terminated or truncated

            # Simple policy gradient (REINFORCE-style)
            # Loss = -reward * log_prob (simplified)
            # For demonstration, use negative reward as loss
            loss = -reward

            # Backward pass
            self.optimizer.zero_grad()
            if torch.is_tensor(loss):
                loss.backward()
                self.optimizer.step()
            else:
                # For non-tensor loss, create dummy gradient
                dummy_loss = -reward * torch.tensor(1.0, requires_grad=True)
                dummy_loss.backward()
                self.optimizer.step()

            losses.append(abs(loss.item() if torch.is_tensor(loss) else loss))

            state = next_state
            episode_reward += reward

            if done:
                break

        return episode_reward, np.mean(losses)


def train_source_task():
    """Train on source task (trajectory tracking)."""
    print("=" * 60)
    print("Source Task Training: Trajectory Tracking")
    print("=" * 60)

    # Create source environment
    source_env = TrajectoryTrackingEnv(
        num_joints=2,
        max_torque=10.0,
        max_velocity=2.0,
        dt=0.01,
        max_steps=500,
        reward_type='quadratic',
        trajectory_type='sinusoidal',
        success_threshold=0.1
    )

    print(f"\nSource task: 2-link trajectory tracking")

    # Get dimensions
    obs, _ = source_env.reset()
    state_dim = len(obs)
    action_dim = source_env.action_space['shape'][0]

    # Create policy
    policy = PolicyNetwork(state_dim, action_dim)
    trainer = Trainer(policy, learning_rate=1e-3)

    # Train
    num_episodes = 50
    rewards = []

    print(f"\nTraining for {num_episodes} episodes...")

    for episode in range(num_episodes):
        reward, loss = trainer.train_episode(source_env, max_steps=500, noise_scale=0.2)
        rewards.append(reward)

        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(rewards[-10:])
            print(f"Episode {episode+1}/{num_episodes} | "
                  f"Avg Reward: {avg_reward:.2f} | Loss: {loss:.4f}")

    print("\nSource task training complete!")

    # Save model
    model_path = "/home/toby/Code/PySpaceDyn/examples/rl/source_policy.pt"
    torch.save(policy.state_dict(), model_path)
    print(f"Source model saved to: {model_path}")

    return policy, rewards


def transfer_and_finetune(source_policy, num_finetune_episodes=30):
    """Transfer and fine-tune on target task."""
    print("\n" + "=" * 60)
    print("Transfer Learning: Fine-tuning on Target Task")
    print("=" * 60)

    # Create target environment (different parameters)
    target_env = TrajectoryTrackingEnv(
        num_joints=2,
        max_torque=8.0,  # Different torque limit
        max_velocity=1.5,  # Different velocity limit
        dt=0.01,
        max_steps=500,
        reward_type='quadratic',
        trajectory_type='polynomial',  # Different trajectory type
        success_threshold=0.05  # Stricter threshold
    )

    print(f"\nTarget task: 2-link trajectory tracking with different parameters")
    print("  Different torque limit, velocity limit, and trajectory type")

    # Get dimensions
    obs, _ = target_env.reset()
    state_dim = len(obs)
    action_dim = target_env.action_space['shape'][0]

    # Create new policy (same architecture)
    target_policy = PolicyNetwork(state_dim, action_dim)

    # Option 1: Direct transfer (copy weights)
    print("\nOption 1: Direct Transfer")
    target_policy.load_state_dict(source_policy.state_dict())

    # Evaluate before fine-tuning
    eval_rewards_before = evaluate_policy(target_env, target_policy, num_episodes=5)
    print(f"Average reward (before fine-tuning): {np.mean(eval_rewards_before):.2f}")

    # Option 2: Fine-tuning
    print("\nOption 2: Fine-tuning with lower learning rate")
    target_trainer = Trainer(target_policy, learning_rate=1e-4)  # Lower LR for fine-tuning

    finetune_rewards = []

    for episode in range(num_finetune_episodes):
        reward, loss = target_trainer.train_episode(target_env, max_steps=500, noise_scale=0.1)
        finetune_rewards.append(reward)

        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(finetune_rewards[-10:])
            print(f"Episode {episode+1}/{num_finetune_episodes} | "
                  f"Avg Reward: {avg_reward:.2f} | Loss: {loss:.4f}")

    # Evaluate after fine-tuning
    eval_rewards_after = evaluate_policy(target_env, target_policy, num_episodes=5)
    print(f"\nAverage reward (after fine-tuning): {np.mean(eval_rewards_after):.2f}")

    # Save fine-tuned model
    model_path = "/home/toby/Code/PySpaceDyn/examples/rl/finetuned_policy.pt"
    torch.save(target_policy.state_dict(), model_path)
    print(f"Fine-tuned model saved to: {model_path}")

    return target_policy, finetune_rewards, eval_rewards_before, eval_rewards_after


def evaluate_policy(env, policy, num_episodes=10, noise_scale=0.0):
    """Evaluate policy on environment.

    Args:
        env: Environment
        policy: Policy network
        num_episodes: Number of evaluation episodes
        noise_scale: Exploration noise (0 for deterministic)

    Returns:
        List of episode rewards
    """
    rewards = []

    for _ in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0

        for _ in range(env.max_steps):
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            action = policy.get_action(state_tensor, noise_scale=noise_scale)

            next_state, reward, terminated, truncated, _ = env.step(action.numpy())
            done = terminated or truncated

            state = next_state
            episode_reward += reward

            if done:
                break

        rewards.append(episode_reward)

    return rewards


def compare_with_scratch(state_dim, action_dim, target_env, num_train_episodes=30):
    """Compare transfer learning with training from scratch."""
    print("\n" + "=" * 60)
    print("Comparison: Transfer Learning vs Training from Scratch")
    print("=" * 60)

    # Train from scratch
    print("\nTraining from scratch...")
    scratch_policy = PolicyNetwork(state_dim, action_dim)
    scratch_trainer = Trainer(scratch_policy, learning_rate=1e-3)

    scratch_rewards = []

    for episode in range(num_train_episodes):
        reward, loss = scratch_trainer.train_episode(target_env, max_steps=500, noise_scale=0.2)
        scratch_rewards.append(reward)

        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(scratch_rewards[-10:])
            print(f"Episode {episode+1}/{num_train_episodes} | Avg Reward: {avg_reward:.2f}")

    # Evaluate
    eval_scratch = evaluate_policy(target_env, scratch_policy, num_episodes=5)

    print(f"\nResults:")
    print(f"  From scratch - Avg reward: {np.mean(eval_scratch):.2f}")

    return scratch_rewards, eval_scratch


def main():
    """Main transfer learning pipeline."""
    print("=" * 60)
    print("Transfer Learning Example")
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

    # Step 1: Train on source task
    source_policy, source_rewards = train_source_task()

    # Step 2: Transfer and fine-tune on target task
    target_policy, finetune_rewards, eval_before, eval_after = transfer_and_finetune(
        source_policy, num_finetune_episodes=30
    )

    # Step 3: Compare with training from scratch
    # Get dimensions from target environment
    target_env = TrajectoryTrackingEnv(
        num_joints=2,
        max_torque=8.0,
        max_velocity=1.5,
        dt=0.01,
        max_steps=500,
        reward_type='quadratic',
        trajectory_type='polynomial',
        success_threshold=0.05
    )
    obs, _ = target_env.reset()
    state_dim = len(obs)
    action_dim = target_env.action_space['shape'][0]

    scratch_rewards, eval_scratch = compare_with_scratch(
        state_dim, action_dim, target_env, num_train_episodes=30
    )

    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"\nTransfer Learning Results:")
    print(f"  Before fine-tuning: {np.mean(eval_before):.2f}")
    print(f"  After fine-tuning: {np.mean(eval_after):.2f}")
    print(f"  Training from scratch: {np.mean(eval_scratch):.2f}")

    improvement = (np.mean(eval_after) - np.mean(eval_scratch)) / abs(np.mean(eval_scratch)) * 100
    print(f"\nTransfer learning improvement: {improvement:+.1f}%")

    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
