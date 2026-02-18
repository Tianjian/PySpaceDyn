# Reinforcement Learning Integration in PySpaceDyn

This document describes the RL integration and usage with PySpaceDyn.

## Overview

PySpaceDyn provides Gym/Gymnasium-compatible environments for reinforcement learning research with space robots. These environments can be used with popular RL frameworks like:

- Stable Baselines3 (SB3)
- Tianshou
- Custom PyTorch implementations
- Other Gym-compatible frameworks

---

## Installation

### Virtual Environment Setup

```bash
# Create venv
python -m venv venv

# Activate (Linux/Mac)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements-optional.txt
```

### Required Packages

```bash
# Core
pip install numpy scipy

# RL frameworks (choose one or more)
pip install stable-baselines3  # SB3
pip install tianshou             # Tianshou

# Visualization
pip install matplotlib gymnasium
```

---

## Environment Interface

### Base Class: SpaceDynEnv

All PySpaceDyn RL environments inherit from `SpaceDynEnv` base class.

```python
from spacedyn.rl import SpaceDynEnv
```

#### Key Methods

```python
# Reset environment
observation, info = env.reset(seed=42)

# Take action
observation, reward, terminated, truncated, info = env.step(action)

# Render (if available)
env.render()

# Close
env.close()
```

#### Spaces

```python
# Observation space
print(env.observation_space)
# {'type': 'Box', 'shape': (11,), 'low': -inf, 'high': inf}

# Action space
print(env.action_space)
# {'type': 'Box', 'shape': (3,), 'low': -1.0, 'high': 1.0}
```

---

## Available Environments

### 1. AttitudeControlEnv

Spacecraft attitude control task.

**Task**: Control spacecraft orientation to match target quaternion.

**Observation**: `[quaternion(4), angular_velocity(3), target_quaternion(4)]`

**Action**: `[torque_x, torque_y, torque_z]` (body frame, normalized to [-1, 1])

**Reward**: Quadratic penalty on attitude error and angular velocity

```python
from spacedyn.rl.environments import AttitudeControlEnv

env = AttitudeControlEnv(
    max_torque=1.0,              # Maximum control torque (Nm)
    max_angular_velocity=1.0,     # Max angular velocity (rad/s)
    dt=0.01,                     # Time step (s)
    max_steps=500,                # Episode length
    reward_type='quadratic',       # 'quadratic', 'l2', or 'sparse'
    target_distance_threshold=0.1  # Success threshold (rad)
)
```

#### Use Cases

- Spacecraft attitude control
- Reaction wheel control
- Magnetorquer control
- Fine pointing maneuvers

### 2. TrajectoryTrackingEnv

Space robot trajectory tracking task.

**Task**: Control joint angles to follow reference trajectory.

**Observation**: `[joint_angles, joint_velocities, target_angles]`

**Action**: `[joint_torques]` (normalized to [-1, 1])

**Reward**: Quadratic penalty on tracking error and velocity

```python
from spacedyn.rl.environments import TrajectoryTrackingEnv

env = TrajectoryTrackingEnv(
    num_joints=2,                # Number of joints
    max_torque=10.0,             # Maximum torque (Nm)
    max_velocity=2.0,              # Max joint velocity (rad/s)
    dt=0.01,                     # Time step (s)
    max_steps=500,                # Episode length
    reward_type='quadratic',       # 'quadratic', 'l2', or 'sparse'
    trajectory_type='sinusoidal',  # 'sinusoidal', 'polynomial', 'random'
    success_threshold=0.05         # Success threshold (rad)
)
```

#### Trajectory Types

- `sinusoidal`: Smooth oscillatory trajectory
- `polynomial`: Fifth-order polynomial point-to-point
- `random`: Random waypoints with interpolation

#### Use Cases

- Robotic arm control
- Manipulator trajectory tracking
- Space robot operations
- Precise positioning

### 3. GraspingEnv

Robotic grasping task.

**Task**: Move gripper to grasp target object.

**Observation**: `[gripper_position(3), gripper_velocity(3), object_position(3)]`

**Action**: `[position_delta_x, position_delta_y, position_delta_z]`

**Reward**: Distance-based reward for grasping

```python
from spacedyn.rl.environments import GraspingEnv

env = GraspingEnv(
    max_position_change=0.1,      # Max position change per step
    dt=0.01,                      # Time step (s)
    max_steps=200,                 # Episode length
    reward_type='distance',         # 'distance', 'dense', or 'sparse'
    grasp_distance_threshold=0.05,   # Success threshold (m)
    grasp_success=True              # Enable grasp success check
)
```

#### Use Cases

- Robotic grasping
- Docking operations
- Capture maneuvers
- Object manipulation

---

## Using with Stable Baselines3

### Basic Training

```python
import gymnasium as gym
from stable_baselines3 import PPO
from spacedyn.rl.environments import AttitudeControlEnv

# Create environment
env = AttitudeControlEnv()

# Wrap for SB3 (if needed)
env = gym.make('SpaceDynAttitudeControl-v0')

# Create PPO agent
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95
)

# Train
model.learn(total_timesteps=100000)

# Save
model.save("ppo_attitude_control")
```

### Evaluation

```python
# Load model
model = PPO.load("ppo_attitude_control")

# Evaluate
obs, _ = env.reset()
total_reward = 0

for _ in range(1000):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward

    if terminated or truncated:
        print(f"Episode reward: {total_reward}")
        obs, _ = env.reset()
        total_reward = 0
```

### Vectorized Environments

```python
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

# Create multiple environments
envs = [
    lambda: AttitudeControlEnv() for _ in range(4)
]

# Wrap
vec_env = SubprocVecEnv(envs)

# Train with vectorized env
model = PPO("MlpPolicy", vec_env, verbose=1)
model.learn(total_timesteps=100000)
```

---

## Using with Tianshou

See `examples/rl/04_tianshou_training.py` for a complete example.

```python
import tianshou as ts
from spacedyn.rl.environments import AttitudeControlEnv

# Create environment
env = AttitudeControlEnv()

# Create vectorized environment
train_envs = ts.env.DummyVectorEnv([
    lambda: AttitudeControlEnv() for _ in range(4)
])

# Define network and policy
# (See example for full implementation)

# Train
result = ts.trainer.onpolicy_trainer(
    policy=policy,
    train_collector=train_collector,
    test_collector=test_collector,
    max_epoch=100,
    step_per_epoch=10000
)
```

---

## Custom RL Implementation

### DQN Example

See `examples/rl/01_dqn_attitude_control.py`.

```python
import torch
import torch.nn as nn
from spacedyn.rl.environments import AttitudeControlEnv

class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return self.net(x)

# Training loop
env = AttitudeControlEnv()
q_network = DQN(env.observation_space['shape'][0],
                  env.action_space['shape'][0])

for episode in range(1000):
    state, _ = env.reset()

    for step in range(env.max_steps):
        # Epsilon-greedy action
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                q_values = q_network(torch.FloatTensor(state))
                action = q_values.argmax().numpy()

        # Step
        next_state, reward, terminated, truncated, info = env.step(action)

        # Store in replay buffer and train
        # ...

        state = next_state

        if terminated or truncated:
            break
```

### PPO Example

See `examples/rl/02_ppo_trajectory.py`.

### SAC Example

See `examples/rl/03_sac_grasping.py`.

---

## Transfer Learning

Transfer learning can be used to adapt policies trained on one task to related tasks.

```python
# Train on source task
source_env = TrajectoryTrackingEnv(trajectory_type='sinusoidal')
model.train(source_env)

# Load and fine-tune on target task
model.load("source_policy.pt")

target_env = TrajectoryTrackingEnv(trajectory_type='polynomial')
model.finetune(target_env, learning_rate=1e-4)  # Lower LR
```

See `examples/rl/05_transfer_learning.py` for a complete example.

---

## Observation/Action Normalization

### Observation Normalization

```python
class NormalizingWrapper:
    def __init__(self, env):
        self.env = env
        self.mean = 0.0
        self.std = 1.0

    def update_stats(self, obs):
        self.mean = 0.9 * self.mean + 0.1 * obs.mean()
        self.std = 0.9 * self.std + 0.1 * obs.std()

    def normalize(self, obs):
        return (obs - self.mean) / (self.std + 1e-8)
```

### Action Noise

```python
from spacedyn.rl.env import ActionNoise

noise = ActionNoise(noise_scale=0.1, noise_type='gaussian')

# Add exploration noise
noisy_action = noise.add_noise(action)
```

---

## Performance Tips

### 1. Environment Optimization

```python
# Use lower resolution/precision for faster training
env = AttitudeControlEnv(dt=0.02)  # Larger time step
```

### 2. Vectorized Training

```python
# Train 4-8 environments in parallel
from stable_baselines3.common.vec_env import SubprocVecEnv
vec_env = SubprocVecEnv([make_env for _ in range(8)])
```

### 3. Buffer Management

```python
# Limit replay buffer size
replay_buffer = ReplayBuffer(capacity=10000)
```

### 4. Early Stopping

```python
# Monitor validation performance
if val_reward > best_reward:
    model.save("best_model")
    best_reward = val_reward
```

---

## Troubleshooting

### Environment Not Resetting

```python
# Always reset after episode ends
if terminated or truncated:
    obs, _ = env.reset()
```

### Action Out of Bounds

```python
# Clip actions to valid range
action = np.clip(action, -1.0, 1.0)
```

### NaN Rewards

```python
# Check for numerical issues
if np.isnan(reward):
    reward = 0.0
```

### Training Instability

```python
# Reduce learning rate
# Increase buffer size
# Use gradient clipping
```

---

## Examples

All examples are in `examples/rl/`:

1. `01_dqn_attitude_control.py` - DQN for attitude control
2. `02_ppo_trajectory.py` - PPO for trajectory tracking
3. `03_sac_grasping.py` - SAC for grasping
4. `04_tianshou_training.py` - Tianshou framework integration
5. `05_transfer_learning.py` - Transfer learning demo

### Running Examples

```bash
# Activate venv
source venv/bin/activate

# Run example
python examples/rl/01_dqn_attitude_control.py
```

---

## References

- Stable Baselines3: https://stable-baselines3.readthedocs.io/
- Tianshou: https://tianshou.readthedocs.io/
- Gymnasium: https://gymnasium.farama.org/

---

**Last Updated**: 2026年2月18日
