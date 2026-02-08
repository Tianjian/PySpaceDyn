
## GPU 兼容性矩阵

| GPU 型号 | 后端 | PyTorch 支持 | 状态 |
|---------|------|-------------|------|
| NVIDIA GeForce RTX 系列 | CUDA | ✅ | 完全支持 |
| NVIDIA Tesla/RTX 服务器卡 | CUDA | ✅ | 完全支持 |
| NVIDIA A100/H100 | CUDA | ✅ | 完全支持 |
| AMD RX 6000/7000 系列 | ROCm 7 | ✅ | 完全支持 |
| AMD Instinct MI200/MI300 | ROCm 7 | ✅ | 完全支持 |
| AMD Vega/RDNA 1/2 | ROCm < 7 | ⚠️ | 部分支持 |
| Intel Arc | CUDA/ROCm | ❌ | 不支持 |

## 安装指南

### NVIDIA GPU (CUDA)

```bash
# 检测 GPU
nvidia-smi

# 安装 PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### AMD GPU (ROCm 7)

```bash
# 检测 GPU
rocm-smi

# 安装 ROCm (Ubuntu)
sudo apt install rocm-hip-sdk rocm-dev

# 安装 PyTorch for ROCm
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm7.0
```

### 验证安装

```python
import torch

print("=" * 50)
print("PyTorch GPU Configuration")
print("=" * 50)
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA/ROCm available: {torch.cuda.is_available()}")
print(f"CUDA/ROCm version: {torch.version.cuda}")

if torch.cuda.is_available():
    print(f"\nGPU Information:")
    print(f"  Device count: {torch.cuda.device_count()}")
    print(f"  Current device: {torch.cuda.current_device()}")
    print(f"  Device name: {torch.cuda.get_device_name(0)}")

    props = torch.cuda.get_device_properties(0)
    print(f"  Total memory: {props.total_memory / 1024**3:.1f} GB")
    print(f"  Compute capability: {props.major}.{props.minor}")

    # 简单的性能测试
    print(f"\nQuick performance test:")
    x = torch.randn(10000, 10000).cuda()
    y = torch.randn(10000, 10000).cuda()
    import time
    start = time.time()
    z = torch.matmul(x, y)
    torch.cuda.synchronize()
    elapsed = time.time() - start
    print(f"  Matrix multiplication (10000x10000): {elapsed*1000:.2f} ms")

print("=" * 50)
```

**预期输出（NVIDIA GPU）**:
```
==================================================
PyTorch GPU Configuration
==================================================
PyTorch version: 2.5.0+cu124
CUDA/ROCm available: True
CUDA/ROCm version: 12.4

GPU Information:
  Device count: 1
  Current device: 0
  Device name: NVIDIA GeForce RTX 3080
  Total memory: 10.0 GB
  Compute capability: 8.6

Quick performance test:
  Matrix multiplication (10000x10000): 45.23 ms
==================================================
```

**预期输出（AMD GPU）**:
```
==================================================
PyTorch GPU Configuration
==================================================
PyTorch version: 2.5.0+rocm7.0
CUDA/ROCm available: True
CUDA/ROCm version: 12.4

GPU Information:
  Device count: 1
  Current device: 0
  Device name: AMD Radeon RX 7900 XTX
  Total memory: 24.0 GB
  Compute capability: 10.3

Quick performance test:
  Matrix multiplication (10000x10000): 38.12 ms
==================================================
```
