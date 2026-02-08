# 更新日志 - CUDA 和 ROCm 7 兼容性

## 更新日期
2025年2月8日

## 更新内容

### 1. 新增 GPU 兼容性文档

创建 `GPU_COMPATIBILITY.md`，详细说明：
- GPU 兼容性矩阵（NVIDIA 和 AMD GPU）
- CUDA 安装指南
- ROCm 7 安装指南
- GPU 配置验证脚本
- 预期输出示例

### 2. 更新 PyTorch 集成文档 (`PYTORCH_INTEGRATION.md`)

**新增功能**：
- `TorchUtils.get_available_device()` - 自动检测最佳设备（CUDA 或 ROCm）
- `TorchUtils.get_device_info()` - 获取详细的 GPU 设备信息
- ROCm 7 专用优化建议
- 混合精度训练的 CUDA/ROCm 兼容性处理
- 数据并行在 ROCm 上的 backend 选择

**更新内容**：
- 设计原则中添加"跨平台：支持 NVIDIA CUDA 和 AMD ROCm 7"
- GPU 加速部分详细说明 CUDA 和 ROCm 的使用
- 添加 ROCm 7 特性说明
- 添加 ROCm 性能调优建议

### 3. 更新项目文档

**README.md**：
- 主要特性中添加"🎮 GPU 加速: 完全支持 NVIDIA CUDA 和 AMD ROCm 7"
- 环境要求中添加 PyTorch 和 CUDA/ROCm 版本要求
- 参考资源中添加 PyTorch CUDA/ROCm 安装链接
- 新增"GPU 支持"章节

**DESIGN.md**：
- 设计目标中添加"GPU 加速：完全支持 NVIDIA CUDA 和 AMD ROCm 7"

## 技术细节

### CUDA 和 ROCm 统一 API

PyTorch 对 CUDA 和 ROCm 使用相同的 API，因此代码无需修改即可在两种平台上运行：

```python
import torch

# 自动检测
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 使用相同 API
model.to(device)
data = data.to(device)
```

### ROCm 7 特性

- 支持 AMD Instinct MI200/MI300 系列
- 支持 AMD Radeon RX 6000/7000 系列
- 性能接近 CUDA 在类似硬件上的表现
- 完全支持 PyTorch 的 CUDA API

### GPU 兼容性矩阵

| GPU 型号 | 后端 | PyTorch 支持 | 状态 |
|---------|------|-------------|------|
| NVIDIA GeForce RTX 系列 | CUDA | ✅ | 完全支持 |
| NVIDIA Tesla/RTX 服务器卡 | CUDA | ✅ | 完全支持 |
| NVIDIA A100/H100 | CUDA | ✅ | 完全支持 |
| AMD RX 6000/7000 系列 | ROCm 7 | ✅ | 完全支持 |
| AMD Instinct MI200/MI300 | ROCm 7 | ✅ | 完全支持 |
| AMD Vega/RDNA 1/2 | ROCm < 7 | ⚠️ | 部分支持 |

## 依赖更新

### requirements-optional.txt
```
# Machine Learning (PyTorch only)
torch>=1.13.0
torchvision>=0.14.0

# Reinforcement Learning (PyTorch-based)
stable-baselines3>=2.0.0
tianshou>=0.5.0

# Automatic Differentiation and Acceleration
numba>=0.56.0
```

移除了：jax, jaxlib, tensorflow, rl-agents

## 安装指南

### NVIDIA GPU (CUDA 12.4+)
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### AMD GPU (ROCm 7.0+)
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm7.0
```

## 验证更新

运行以下代码验证 GPU 支持：

```python
import torch
from spacedyn.utils.torch_utils import TorchUtils

# 获取设备信息
device_info = TorchUtils.get_device_info()
print(f"Available GPUs: {device_info['device_count']}")

# 选择设备
device = TorchUtils.get_available_device()
print(f"Using device: {device}")
```

## 向后兼容性

✅ 所有更改完全向后兼容
✅ 没有破坏性 API 变更
✅ CPU 模式继续正常工作
✅ 现有代码无需修改即可使用 CUDA 或 ROCm

## 相关文档

- `GPU_COMPATIBILITY.md` - GPU 兼容性和安装指南
- `PYTORCH_INTEGRATION.md` - PyTorch 集成和 GPU 加速
- `README.md` - 项目概述和快速开始
- `DESIGN.md` - 设计文档

## 后续计划

- [ ] 添加 Intel GPU (SYCL) 支持
- [ ] 添加 GPU 性能基准测试
- [ ] 添加更多 ROCm 优化示例
- [ ] 添加分布式训练文档
