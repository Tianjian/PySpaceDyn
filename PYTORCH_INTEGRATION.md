# PyTorch 集成设计文档

## 概述

PySpaceDyn 深度集成 PyTorch 作为唯一的机器学习框架，提供高效、灵活的深度学习和强化学习支持。

## 设计原则

1. **单一框架**: 仅使用 PyTorch，避免多框架带来的复杂性
2. **GPU 友好**: 充分利用 PyTorch 的 GPU 加速能力（CUDA 和 ROCm）
3. **无缝集成**: NumPy 和 PyTorch Tensor 之间无缝转换
4. **高效训练**: 支持 GPU 批量训练和并行计算
5. **跨平台**: 支持 NVIDIA CUDA 和 AMD ROCm 7

## 依赖管理

### 核心依赖

```txt
# Machine Learning (PyTorch only)
torch>=1.13.0
torchvision>=0.14.0

# Reinforcement Learning (PyTorch-based)
stable-baselines3>=2.0.0
tianshou>=0.5.0

# Automatic Differentiation and Acceleration
numba>=0.56.0
```

### 依赖说明

- **torch**: PyTorch 核心库，用于深度学习
- **torchvision**: 视觉处理工具（用于图像观测空间）
- **stable-baselines3**: 基于 PyTorch 的强化学习算法库
- **tianshou**: 基于 PyTorch 的通用强化学习框架
- **numba**: JIT 编译加速（与 PyTorch 互补）

## PyTorch 集成模块

### 1. 数据转换工具 (spacedyn/utils/torch_utils.py)

```python
import torch
import numpy as np

class TorchUtils:
    """PyTorch 与 NumPy 之间的数据转换工具"""

    @staticmethod
    def get_available_device() -> str:
        """
        自动检测最佳可用设备（CUDA 或 ROCm）

        返回:
            设备字符串 ('cuda', 'cpu', 或特定的 GPU 设备)
        """
        # 检测 CUDA (NVIDIA) 或 ROCm (AMD)
        if torch.cuda.is_available():
            return 'cuda'
        # 如果未来添加了 ROCm 专用检测，可以在这里添加
        # 目前 PyTorch 对 ROCm 和 CUDA 使用相同的 API
        return 'cpu'

    @staticmethod
    def get_device_info() -> dict:
        """
        获取 GPU 设备信息

        返回:
            包含设备信息的字典
        """
        info = {
            'available': torch.cuda.is_available(),
            'device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
            'current_device': torch.cuda.current_device() if torch.cuda.is_available() else None,
        }

        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                info[f'device_{i}'] = {
                    'name': props.name,
                    'total_memory': props.total_memory / 1024**3,  # GB
                    'compute_capability': f"{props.major}.{props.minor}",
                    'multi_processor_count': props.multi_processor_count,
                }

        return info

    @staticmethod
    def numpy_to_tensor(array: np.ndarray, device: str = None) -> torch.Tensor:
        """
        将 NumPy 数组转换为 PyTorch Tensor

        参数:
            array: NumPy 数组
            device: 设备 ('cpu', 'cuda', 'cuda:0', etc.)
                     如果为 None，自动选择最佳设备

        返回:
            PyTorch Tensor
        """
        if device is None:
            device = TorchUtils.get_available_device()

        return torch.from_numpy(array).float().to(device)

    @staticmethod
    def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
        """
        将 PyTorch Tensor 转换为 NumPy 数组

        参数:
            tensor: PyTorch Tensor

        返回:
            NumPy 数组
        """
        return tensor.cpu().detach().numpy()

    @staticmethod
    def state_to_tensor(sv: SpaceDynState, device: str = None) -> torch.Tensor:
        """
        将系统状态转换为 PyTorch Tensor

        参数:
            sv: SpaceDynState 对象
            device: 设备

        返回:
            包含完整状态的 Tensor
        """
        components = [
            sv.base_position,
            sv.base_quaternion,
            sv.base_velocity,
            sv.base_angular_velocity,
            sv.joint_angles,
            sv.joint_velocities,
        ]

        # 展平并转换为 Tensor
        state = np.concatenate(components)
        return TorchUtils.numpy_to_tensor(state, device)

    @staticmethod
    def tensor_to_action(tensor: torch.Tensor) -> np.ndarray:
        """
        将 Tensor 动作转换为 NumPy 数组

        参数:
            tensor: 动作 Tensor

        返回:
            NumPy 动作数组
        """
        return TorchUtils.tensor_to_numpy(tensor)
```

### 2. PyTorch 神经网络模型 (spacedyn/ml/networks.py)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ActorNetwork(nn.Module):
    """Actor 网络（策略网络）"""

    def __init__(self, state_dim: int, action_dim: int,
                 hidden_dims: list = [256, 256],
                 action_range: tuple = (-1, 1)):
        super(ActorNetwork, self).__init__()

        layers = []
        input_dim = state_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, action_dim))
        layers.append(nn.Tanh())

        self.network = nn.Sequential(*layers)

        # 动作范围缩放
        self.action_scale = torch.tensor((action_range[1] - action_range[0]) / 2)
        self.action_bias = torch.tensor((action_range[1] + action_range[0]) / 2)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        action = self.network(state)
        # 缩放到实际动作范围
        return action * self.action_scale + self.action_bias

class CriticNetwork(nn.Module):
    """Critic 网络（价值网络）"""

    def __init__(self, state_dim: int, action_dim: int,
                 hidden_dims: list = [256, 256]):
        super(CriticNetwork, self).__init__()

        # Q1 网络
        layers_q1 = []
        input_dim = state_dim + action_dim
        for hidden_dim in hidden_dims:
            layers_q1.append(nn.Linear(input_dim, hidden_dim))
            layers_q1.append(nn.ReLU())
            input_dim = hidden_dim
        layers_q1.append(nn.Linear(input_dim, 1))
        self.q1 = nn.Sequential(*layers_q1)

        # Q2 网络（双 Q 学习）
        layers_q2 = []
        input_dim = state_dim + action_dim
        for hidden_dim in hidden_dims:
            layers_q2.append(nn.Linear(input_dim, hidden_dim))
            layers_q2.append(nn.ReLU())
            input_dim = hidden_dim
        layers_q2.append(nn.Linear(input_dim, 1))
        self.q2 = nn.Sequential(*layers_q2)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> tuple:
        """前向传播，返回两个 Q 值"""
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa), self.q2(sa)

    def Q1(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """只返回 Q1 的值"""
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa)

class FeatureExtractor(nn.Module):
    """特征提取网络"""

    def __init__(self, input_dim: int, feature_dim: int = 256):
        super(FeatureExtractor, self).__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, feature_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """提取特征"""
        return self.encoder(x)
```

### 3. PyTorch 兼容的 Gym 环境 (spacedyn/mujoco_wrapper/torch_env.py)

```python
import gymnasium as gym
from gymnasium import spaces
import torch
import numpy as np
from spacedyn.utils.torch_utils import TorchUtils
from spacedyn.mujoco_wrapper import SpaceDynEnv

class TorchSpaceDynEnv(SpaceDynEnv):
    """PyTorch 友好的 SpaceDyn 环境包装器（支持 CUDA 和 ROCm）"""

    def __init__(self, base_env: SpaceDynEnv, device: str = None):
        """
        初始化

        参数:
            base_env: 基础 SpaceDynEnv 环境
            device: PyTorch 设备 ('cpu', 'cuda', 'cuda:0', etc.)
                     如果为 None，自动选择最佳设备（优先 CUDA/ROCm）
        """
        self.base_env = base_env
        self.device = device if device else TorchUtils.get_available_device()

        # 打印设备信息
        device_info = TorchUtils.get_device_info()
        if device_info['available']:
            print(f"Using GPU device: {self.device}")
            for i in range(device_info['device_count']):
                gpu_info = device_info[f'device_{i}']
                print(f"  GPU {i}: {gpu_info['name']}, "
                      f"{gpu_info['total_memory']:.1f} GB")
        else:
            print("Using CPU device (no CUDA/ROCm GPU available)")

        # 保持 Gym 环境接口
        self.action_space = base_env.action_space
        self.observation_space = base_env.observation_space
        self.metadata = base_env.metadata

    def reset(self, seed=None, options=None):
        """重置环境，返回 Tensor 观测"""
        obs, info = self.base_env.reset(seed=seed, options=options)
        obs_tensor = TorchUtils.numpy_to_tensor(obs, self.device)
        return obs_tensor, info

    def step(self, action: torch.Tensor):
        """
        执行一步

        参数:
            action: PyTorch Tensor 动作

        返回:
            obs: Tensor 观测
            reward: float 奖励
            done: bool 是否终止
            truncated: bool 是否截断
            info: dict 信息
        """
        # 将 Tensor 动作转换为 NumPy
        action_np = TorchUtils.tensor_to_action(action)

        # 执行环境步
        obs, reward, done, truncated, info = self.base_env.step(action_np)

        # 转换观测为 Tensor
        obs_tensor = TorchUtils.numpy_to_tensor(obs, self.device)

        return obs_tensor, reward, done, truncated, info

    def render(self):
        """渲染环境"""
        return self.base_env.render()

    def close(self):
        """关闭环境"""
        return self.base_env.close()
```

### 4. 强化学习训练器 (spacedyn/ml/trainers.py)

```python
import torch
import torch.optim as optim
from typing import List, Tuple
import numpy as np

class DQNTrainer:
    """DQN 训练器"""

    def __init__(self, q_network: torch.nn.Module,
                 lr: float = 3e-4,
                 gamma: float = 0.99,
                 device: str = None):
        """
        初始化

        参数:
            q_network: Q 网络
            lr: 学习率
            gamma: 折扣因子
            device: 设备
        """
        self.q_network = q_network.to(device)
        self.target_network = q_network.to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.gamma = gamma
        self.device = device

    def train_step(self, batch: dict) -> dict:
        """
        训练一步

        参数:
            batch: 包含状态、动作、奖励、下一状态、done 的 batch

        返回:
            训练指标
        """
        # 转换数据为 Tensor
        states = batch['states'].to(self.device)
        actions = batch['actions'].to(self.device)
        rewards = batch['rewards'].to(self.device)
        next_states = batch['next_states'].to(self.device)
        dones = batch['dones'].to(self.device)

        # 计算 Q 值
        q_values = self.q_network(states).gather(1, actions.unsqueeze(1))

        # 计算 TD 目标
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            td_target = rewards + self.gamma * next_q_values * (1 - dones)

        # 计算 loss
        loss = F.mse_loss(q_values.squeeze(), td_target)

        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {
            'loss': loss.item(),
            'q_value': q_values.mean().item()
        }

    def update_target_network(self):
        """更新目标网络"""
        self.target_network.load_state_dict(self.q_network.state_dict())

class PPOTrainer:
    """PPO 训练器"""

    def __init__(self, actor: torch.nn.Module, critic: torch.nn.Module,
                 actor_lr: float = 3e-4, critic_lr: float = 1e-3,
                 gamma: float = 0.99, gae_lambda: float = 0.95,
                 clip_eps: float = 0.2, device: str = None):
        """
        初始化

        参数:
            actor: Actor 网络
            critic: Critic 网络
            actor_lr: Actor 学习率
            critic_lr: Critic 学习率
            gamma: 折扣因子
            gae_lambda: GAE lambda
            clip_eps: PPO clip epsilon
            device: 设备
        """
        self.actor = actor.to(device)
        self.critic = critic.to(device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.device = device

    def compute_gae(self, rewards: torch.Tensor,
                   values: torch.Tensor,
                   dones: torch.Tensor) -> torch.Tensor:
        """
        计算广义优势估计 (GAE)

        参数:
            rewards: 奖励序列
            values: 价值估计
            dones: 终止标志

        返回:
            GAE 优势
        """
        advantages = torch.zeros_like(rewards)
        last_advantage = 0

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]

            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            advantages[t] = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * last_advantage
            last_advantage = advantages[t]

        return advantages

    def train_step(self, rollout: dict) -> dict:
        """
        训练一步

        参数:
            rollout: 包含完整轨迹的 rollout

        返回:
            训练指标
        """
        states = rollout['states'].to(self.device)
        actions = rollout['actions'].to(self.device)
        old_log_probs = rollout['log_probs'].to(self.device)
        advantages = rollout['advantages'].to(self.device)
        returns = rollout['returns'].to(self.device)

        # 计算 PPO loss
        dist = self.actor(states)
        log_probs = dist.log_prob(actions)
        ratio = torch.exp(log_probs - old_log_probs)

        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages
        actor_loss = -torch.min(surr1, surr2).mean()

        # Critic loss
        value_pred = self.critic(states).squeeze()
        critic_loss = F.mse_loss(value_pred, returns)

        # 更新 Actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # 更新 Critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        return {
            'actor_loss': actor_loss.item(),
            'critic_loss': critic_loss.item(),
            'policy_ratio': ratio.mean().item()
        }
```

### 5. 使用示例

#### 示例 1: 使用 Stable-Baselines3

```python
import gymnasium as gym
from stable_baselines3 import PPO
from spacedyn.mujoco_wrapper import SpaceDynEnv
import torch

# 创建环境
env = SpaceDynEnv(model)

# 训练 PPO 智能体（自动使用 PyTorch + CUDA）
device = "cuda" if torch.cuda.is_available() else "cpu"
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    device=device,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2
)

model.learn(total_timesteps=1_000_000)

# 测试
obs, _ = env.reset()
for _ in range(1000):
    action, _ = model.predict(obs)
    obs, reward, done, _, info = env.step(action)
    if done:
        obs, _ = env.reset()
```

#### 示例 2: 使用自定义 PyTorch 训练器

```python
import torch
from spacedyn.mujoco_wrapper import SpaceDynEnv
from spacedyn.ml.networks import ActorNetwork, CriticNetwork
from spacedyn.ml.trainers import PPOTrainer
from spacedyn.utils.torch_utils import TorchUtils

# 创建环境
env = SpaceDynEnv(model)

# 创建网络
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]

actor = ActorNetwork(state_dim, action_dim)
critic = CriticNetwork(state_dim, action_dim)

# 创建训练器
device = "cuda" if torch.cuda.is_available() else "cpu"
trainer = PPOTrainer(actor, critic, device=device)

# 训练循环
num_episodes = 1000
for episode in range(num_episodes):
    obs, _ = env.reset()
    done = False
    episode_reward = 0

    # 收集轨迹
    states, actions, rewards, log_probs, values, dones = [], [], [], [], [], []

    while not done:
        state_tensor = TorchUtils.numpy_to_tensor(obs, device)

        with torch.no_grad():
            dist = actor(state_tensor)
            value = critic(state_tensor)
            action = dist.sample()
            log_prob = dist.log_prob(action)

        obs, reward, done, _, _ = env.step(TorchUtils.tensor_to_action(action))

        states.append(obs)
        actions.append(TorchUtils.tensor_to_action(action))
        rewards.append(reward)
        log_probs.append(log_prob.cpu().item())
        values.append(value.cpu().item())
        dones.append(done)
        episode_reward += reward

    # 转换为 Tensor
    states = torch.tensor(np.array(states)).float().to(device)
    actions = torch.tensor(np.array(actions)).float().to(device)
    log_probs = torch.tensor(log_probs).float().to(device)
    values = torch.tensor(values).float().to(device)
    rewards = torch.tensor(rewards).float().to(device)
    dones = torch.tensor(dones, dtype=torch.float32).to(device)

    # 计算 GAE
    advantages = trainer.compute_gae(rewards, values, dones)
    returns = advantages + values

    # 标准化优势
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # 训练
    rollout = {
        'states': states,
        'actions': actions,
        'log_probs': log_probs,
        'advantages': advantages,
        'returns': returns
    }

    metrics = trainer.train_step(rollout)

    if episode % 100 == 0:
        print(f"Episode {episode}, Reward: {episode_reward:.2f}")
        print(f"Actor Loss: {metrics['actor_loss']:.4f}, Critic Loss: {metrics['critic_loss']:.4f}")
```

#### 示例 3: GPU 批量推理

```python
import torch
from spacedyn.utils.torch_utils import TorchUtils

# 准备批量状态
batch_states = np.random.rand(100, state_dim)  # 100 个状态

# 转换为 Tensor 并移到 GPU
batch_tensor = TorchUtils.numpy_to_tensor(batch_states, device='cuda')

# 批量推理
with torch.no_grad():
    batch_actions = actor(batch_tensor)

# 转换回 NumPy
batch_actions_np = TorchUtils.tensor_to_numpy(batch_actions)
```

## 性能优化

### 1. GPU 加速（CUDA 和 ROCm 兼容）

```python
# 自动检测并使用最佳 GPU（NVIDIA CUDA 或 AMD ROCm）
device = torch.device(TorchUtils.get_available_device())

# 打印设备信息
device_info = TorchUtils.get_device_info()
print(f"Available GPUs: {device_info['device_count']}")
if device_info['available']:
    for i in range(device_info['device_count']):
        gpu = device_info[f'device_{i}']
        print(f"  GPU {i}: {gpu['name']} ({gpu['total_memory']:.1f} GB)")

# 移动模型到 GPU
model.to(device)

# 批量处理
batch_size = 128
states = sample_states(batch_size)  # [batch_size, state_dim]
states_tensor = TorchUtils.numpy_to_tensor(states, device)
actions = model(states_tensor)  # GPU 批量推理

# 选择特定 GPU（多 GPU 系统）
if device_info['device_count'] > 1:
    device = 'cuda:1'  # 使用第二个 GPU
    model.to(device)
```

#### ROCm 7 支持

ROCm (Radeon Open Compute) 是 AMD 的开源 GPU 计算平台。PyTorch 对 ROCm 提供了与 CUDA 相同的 API，因此代码无需修改即可在 AMD GPU 上运行。

**ROCm 7 特性**：
- 支持 AMD Instinct MI200 系列、RX 6000/7000 系列等 GPU
- 性能接近 CUDA 在类似硬件上的表现
- 与 PyTorch 完全兼容（ROCm 版 PyTorch）

**安装 ROCm 版 PyTorch**：

```bash
# 对于 AMD GPU (ROCm)
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm7.0

# 或者使用 conda
conda install pytorch torchvision pytorch-cuda=12.4 -c pytorch -c nvidia  # NVIDIA
```

**验证 ROCm 安装**：

```python
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA/ROCm available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA/ROCm version: {torch.version.cuda}")
    print(f"GPU count: {torch.cuda.device_count()}")
    print(f"Current device: {torch.cuda.current_device()}")
    print(f"Device name: {torch.cuda.get_device_name(0)}")
```

### 2. 混合精度训练（自动适配 CUDA 和 ROCm）

```python
try:
    # CUDA/ROCm 原生 AMP（自动混合精度）
    from torch.cuda.amp import autocast, GradScaler

    scaler = GradScaler()

    for batch in dataloader:
        states, actions, rewards, next_states = batch

        with autocast():
            q_values = model(states)
            loss = compute_loss(q_values, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

except ImportError:
    # CPU 或不支持 AMP 的情况
    print("AMP not available, using full precision")
    for batch in dataloader:
        states, actions, rewards, next_states = batch
        q_values = model(states)
        loss = compute_loss(q_values, targets)
        loss.backward()
        optimizer.step()
```

### 3. 数据并行（多 GPU 支持）

```python
# 检测可用 GPU 数量
num_gpus = torch.cuda.device_count()
print(f"Available GPUs: {num_gpus}")

if num_gpus > 1:
    # 使用 DataParallel 自动分配到多个 GPU
    model = nn.DataParallel(model)
    model.to('cuda')
    print(f"Using DataParallel across {num_gpus} GPUs")

    # 或者使用 DistributedDataParallel（更高效，推荐用于训练）
    from torch.nn.parallel import DistributedDataParallel as DDP
    import torch.distributed as dist

    # 初始化进程组
    dist.init_process_group(backend='nccl' if torch.cuda.is_available() else 'gloo')

    # 将模型包装到 DDP
    model = model.to('cuda')
    model = DDP(model, device_ids=[torch.cuda.current_device()])
    print(f"Using DistributedDataParallel across {num_gpus} GPUs")

    # 注意：对于 AMD ROCm，backend 应为 'gloo' 或 'nccl' (如果支持)
    # dist.init_process_group(backend='gloo')
```

### 4. ROCm 特定优化

```python
# ROCm 性能调优建议
def optimize_for_rocm():
    """
    针对 ROCm GPU 的性能优化
    """
    if not torch.cuda.is_available():
        return False

    # 检测是否为 ROCm
    gpu_name = torch.cuda.get_device_name(0).lower()
    is_rocm = any(m in gpu_name for m in ['amd', 'radeon', 'instinct'])

    if is_rocm:
        print("ROCm GPU detected, applying optimizations...")

        # ROCm 优化建议
        # 1. 使用较大的 batch size（ROCm 对大 batch 性能更好）
        # 2. 启用 cudnn benchmark（ROCm 也支持类似优化）
        torch.backends.cudnn.benchmark = True

        # 3. 启用 TF32（ROCm 7+ 支持）
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            print("TF32 enabled for better performance on ROCm 7+")
        except:
            pass

        return True

    return False
```

## 与其他框架的对比

| 特性 | PyTorch | TensorFlow | JAX |
|------|---------|------------|-----|
| GPU 支持 | ✅ 原生 | ✅ 原生 | ✅ 原生 |
| 易用性 | ✅ 优秀 | ⚠️ 中等 | ⚠️ 中等 |
| 文档 | ✅ 丰富 | ✅ 丰富 | ⚠️ 较少 |
| RL 生态 | ✅ 丰富 | ✅ 丰富 | ⚠️ 较少 |
| 调试 | ✅ 简单 | ⚠️ 复杂 | ⚠️ 复杂 |
| 灵活性 | ✅ 高 | ⚠️ 中等 | ✅ 高 |

## 总结

PySpaceDyn 选择 PyTorch 作为唯一的机器学习框架，基于以下原因：

1. **生态丰富**: Stable-Baselines3、Tianshou 等优秀 RL 库
2. **易用性**: 直观的 API，易于调试
3. **性能**: 优秀的 GPU 加速支持
4. **灵活性**: 动态图，便于研究
5. **社区**: 活跃的社区和丰富的文档

所有机器学习和强化学习功能都将基于 PyTorch 实现。
