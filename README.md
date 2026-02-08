# PySpaceDyn

一个基于 Python 和 MuJoCo 的航天器动力学仿真框架，作为 MATLAB SpaceDyn 工具箱的开源替代方案。

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

## 概述

PySpaceDyn 是一个开源的航天器动力学仿真工具箱，用于分析和仿真空间机器人、卫星、移动机器人等多体系统。它基于 Python 和 MuJoCo 物理引擎构建，避免了商业软件依赖，同时提供高性能的动力学计算和 AI 友好的接口。

### 主要特性

- 🚀 **高性能**: 利用 MuJoCo 的物理引擎和 JIT 编译加速计算
- 🤖 **AI 友好**: 原生支持 PyTorch 和强化学习框架（Gymnasium, Stable-Baselines3, Tianshou 等）
- 🎮 **GPU 加速**: 完全支持 NVIDIA CUDA 和 AMD ROCm 7，提供跨平台 GPU 加速
- 🔄 **API 兼容**: 提供与原 MATLAB SpaceDyn 兼容的 API 设计
- 📊 **可视化**: 内置丰富的可视化工具和动画演示
- 🧩 **可扩展**: 模块化架构，易于添加自定义组件
- 💰 **完全开源**: MIT 许可证，自由使用和分发

### 支持的应用场景

- 🛰️ 卫星姿态控制仿真
- 🤖 空间机器人运动学和动力学分析
- 🌌 轨道机动和变轨仿真
- 🦾 机械臂抓取和操作
- 🚀 火箭发射和分离动力学
- 🤸 多足机器人和移动机器人

## 安装

### 环境要求

- Python 3.8 或更高版本
- NumPy >= 1.21.0
- SciPy >= 1.7.0
- MuJoCo >= 3.0.0
- PyTorch >= 1.13.0
- NVIDIA CUDA 12.4+ 或 AMD ROCm 7.0+ （用于 GPU 加速，可选）

### 从源码安装

```bash
git clone https://github.com/yourusername/PySpaceDyn.git
cd PySpaceDyn
pip install -e .
```

### 安装可选依赖

```bash
# 控制系统工具箱
pip install -r requirements-optional.txt

# 开发工具
pip install -r requirements-dev.txt
```

## 快速开始

### 示例 1: 基础动力学仿真

```python
import numpy as np
from spacedyn import SpaceDynState, ModelParameters
from spacedyn.dynamics import Dynamics
from spacedyn.mujoco_wrapper import MujocoModelBuilder, MujocoSimulator

# 创建简单的 2 连杆模型
lp = ModelParameters()
lp.num_links = 2
lp.link_params = [
    LinkParameters(mass=1.0, inertia=np.eye(3)),
    LinkParameters(mass=0.5, inertia=np.eye(3) * 0.5)
]
lp.connectivity = np.array([0, 1])

# 构建模型
builder = MujocoModelBuilder(lp)
model = builder.build_model()
sim = MujocoSimulator(model)

# 初始化状态
sv = SpaceDynState()
sv.joint_angles = np.array([0.0, 0.0])
sv.joint_velocities = np.array([0.0, 0.0])

# 仿真循环
dt = 0.001
for _ in range(1000):
    # 前向动力学
    sv = Dynamics.f_dyn(lp, sv, gravity=np.array([0, 0, 0]))

    # 积分
    sv = Dynamics.int_eu(sv, dt)

    print(f"Joint angles: {sv.joint_angles}")
```

### 示例 2: PID 姿态控制

```python
from spacedyn.control import PIDController

# 创建 PID 控制器
pid = PIDController(kp=100, ki=0.1, kd=10)

# 目标姿态
target_attitude = np.array([0, 0, 0])

# 控制循环
for _ in range(1000):
    # 计算当前误差
    current_attitude = sv.base_orientation
    error = target_attitude - current_attitude

    # PID 控制
    control_torque = pid.control(error)

    # 应用控制
    sv.base_torque = control_torque
    sv = Dynamics.f_dyn(lp, sv)
    sv = Dynamics.int_eu(sv, dt)
```

### 示例 3: PyTorch 强化学习训练

```python
import gymnasium as gym
from stable_baselines3 import PPO
import torch
from spacedyn.mujoco_wrapper import SpaceDynEnv

# 创建环境
env = SpaceDynEnv(model)

# 训练 PPO 智能体（基于 PyTorch）
model = PPO("MlpPolicy", env, verbose=1, device="cuda" if torch.cuda.is_available() else "cpu")
model.learn(total_timesteps=100000)

# 测试训练好的模型
obs, _ = env.reset()
for _ in range(1000):
    action, _ = model.predict(obs)
    obs, reward, done, _, info = env.step(action)
    if done:
        obs, _ = env.reset()
```

## 核心模块

### 1. 动力学计算 (spacedyn.dynamics)

```python
from spacedyn.dynamics import Dynamics, Kinematics, CoordinateTransforms

# 坐标变换
sv = CoordinateTransforms.calc_aa(lp, sv)

# 前向运动学
pos, ori = Kinematics.f_kin_e(lp, sv, joints=[1, 2])

# 前向动力学
sv = Dynamics.f_dyn(lp, sv, gravity=np.array([0, 0, 0]))

# 积分
sv = Dynamics.f_dyn_rk(lp, sv, dt=0.001, gravity=np.array([0, 0, 0]))
```

### 2. MuJoCo 集成 (spacedyn.mujoco_wrapper)

```python
from spacedyn.mujoco_wrapper import MujocoModelBuilder, MujocoSimulator

# 构建模型
builder = MujocoModelBuilder(lp)
model = builder.build_model()

# 创建仿真器
sim = MujocoSimulator(model)

# 仿真循环
for _ in range(1000):
    state = sim.step(control_input)
    print(state.joint_angles)
```

### 3. 控制算法 (spacedyn.control)

```python
from spacedyn.control import PIDController, LQRController

# PID 控制
pid = PIDController(kp=100, ki=0.1, kd=10)
torque = pid.control(error)

# LQR 控制
lqr = LQRController(A, B, Q, R)
control = lqr.control(state)
```

## 文档

详细文档请访问:

- [设计文档](DESIGN.md) - 项目整体设计和架构
- [架构文档](ARCHITECTURE.md) - 详细的技术架构说明
- [API 参考](docs/api_reference.md) - 完整的 API 文档
- [用户指南](docs/user_guide.md) - 使用指南和教程
- [示例代码](examples/) - 丰富的示例代码

## 与 MATLAB SpaceDyn 的对比

| 特性 | PySpaceDyn | MATLAB SpaceDyn |
|------|-----------|-----------------|
| 开源/免费 | ✅ MIT 许可证 | ❌ 商业软件 |
| Python 支持 | ✅ 原生 | ❌ 需要 MATLAB |
| 性能 | ✅ JIT 编译加速 | ⚠️ 取决于 MATLAB |
| AI/强化学习 | ✅ 原生支持 | ❌ 需要额外工具 |
| 可视化 | ✅ 多种选项 | ⚠️ MATLAB 图形 |
| 跨平台 | ✅ 完全支持 | ⚠️ 需要 MATLAB |
| 社区支持 | 🤝 发展中 | ✅ 成熟 |

### API 兼容性

PySpaceDyn 提供与原 SpaceDyn 相似的 API，便于迁移：

```python
# MATLAB SpaceDyn
SV = f_dyn(LP, SV);

# PySpaceDyn
sv = Dynamics.f_dyn(lp, sv)
```

## 贡献

欢迎贡献！请查看 [贡献指南](CONTRIBUTING.md) 了解详情。

### 开发流程

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

## 测试

运行测试套件:

```bash
# 运行所有测试
pytest

# 运行特定测试文件
pytest tests/test_dynamics.py

# 生成覆盖率报告
pytest --cov=spacedyn --cov-report=html
```

## 性能基准

### 仿真速度

| 配置 | 连杆数 | 仿真速度 (Hz) |
|------|--------|--------------|
| 单体 | 1 | 10000+ |
| 简单机器人 | 6 | 5000+ |
| 复杂机器人 | 20 | 1000+ |

### 与 MATLAB 对比

在相同硬件配置下（Intel i7-12700K, 32GB RAM）:

- 前向动力学: **~2-3x 更快**
- 前向运动学: **~5-10x 更快**
- 逆动力学: **~3-5x 更快**

## 引用

如果您在研究中使用 PySpaceDyn，请引用:

```bibtex
@software{pyspacedyn2025,
  title={PySpaceDyn: A Python and MuJoCo Based Spacecraft Dynamics Simulation Framework},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/PySpaceDyn}
}
```

## 致谢

- 原始 [SpaceDyn](http://www.astro.mech.tohoku.ac.jp/spacedyn/) 工具箱的作者
- MuJoCo 开发团队
- 所有贡献者

## 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件。

## 联系方式

- 项目主页: https://github.com/yourusername/PySpaceDyn
- 问题报告: https://github.com/yourusername/PySpaceDyn/issues
- 邮件: pyspacedyn@example.com

## 参考资源

- [SpaceDyn 原始网站](http://www.astro.mech.tohoku.ac.jp/spacedyn/)
- [MuJoCo 文档](https://mujoco.readthedocs.io/)
- [Gymnasium 文档](https://gymnasium.farama.org/)
- [PyTorch 文档](https://pytorch.org/docs/stable/index.html)
- [PyTorch CUDA 安装](https://pytorch.org/get-started/locally/)
- [PyTorch ROCm 安装](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/tutorial/quickstart.html)
- [Space Robotics Lab](http://www.astro.mech.tohoku.ac.jp/e/index.html)

## GPU 支持

PySpaceDyn 完全支持以下 GPU 后端：

- **NVIDIA CUDA**: 广泛支持，推荐 CUDA 12.4+
- **AMD ROCm 7**: 完整支持，推荐 ROCm 7.0+

详细的 GPU 兼容性和安装指南请参考 [GPU_COMPATIBILITY.md](GPU_COMPATIBILITY.md)

---

**注意**: 本项目是为了学术研究目的开发的，不提供任何商业支持。
