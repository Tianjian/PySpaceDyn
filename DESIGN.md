# PySpaceDyn 设计文档

## 项目概述

PySpaceDyn 是一个基于 Python 和 MuJoCo 的航天器动力学仿真框架，作为 MATLAB SpaceDyn 工具箱的开源替代方案。该项目支持空间机器人、卫星、移动机器人等多体系统的运动学和动力学分析与仿真。

## 设计目标

1. **完全开源免费** - 避免依赖 MATLAB 等商业软件
2. **高性能仿真** - 利用 MuJoCo 的物理引擎和 JIT 编译
3. **AI 友好** - 原生支持强化学习和深度学习集成
4. **GPU 加速** - 完全支持 NVIDIA CUDA 和 AMD ROCm 7，跨平台 GPU 加速
5. **API 兼容** - 尽可能保持与原 SpaceDyn 相似的 API 设计
6. **易于扩展** - 模块化架构，支持自定义组件

## 核心架构

### 1. 数据模型层 (spacedyn/models)

#### 1.1 参数定义 (parameters.py)
```python
class LinkParameters:
    """链路参数定义"""
    - mass: float                    # 质量
    - inertia: np.ndarray (3x3)      # 惯性张量
    - center_of_mass: np.ndarray     # 质心位置（相对连杆坐标系）
    - length: float                  # 连杆长度

class JointParameters:
    """关节参数定义"""
    - joint_type: 'R' or 'P'         # 关节类型（旋转/平移）
    - axis: np.ndarray               # 关节轴线向量
    - position: np.ndarray           # 关节位置（相对父连杆）

class ModelParameters:
    """完整模型参数"""
    - num_links: int                 # 连杆数量
    - link_params: List[LinkParameters]
    - joint_params: List[JointParameters]
    - connectivity: np.ndarray       # 连接关系 BB
    - end_effectors: List[int]        # 末端执行器索引
```

#### 1.2 状态变量 (state.py)
```python
class SpaceDynState:
    """系统状态变量"""
    # 基座状态
    - base_position: np.ndarray (3,)        # 基座位置 R0
    - base_orientation: np.ndarray (3,3)    # 基座姿态 A0
    - base_velocity: np.ndarray (3,)        # 基座线速度 v0
    - base_angular_velocity: np.ndarray (3,) # 基座角速度 w0
    - base_quaternion: np.ndarray (4,)     # 基座四元数 Qtn0

    # 关节状态
    - joint_angles: np.ndarray              # 关节角度 q
    - joint_velocities: np.ndarray         # 关节速度 qd
    - joint_accelerations: np.ndarray       # 关节加速度 qdd

    # 连杆状态
    - link_positions: List[np.ndarray]     # 连杆位置 RR
    - link_velocities: List[np.ndarray]    # 连杆速度 vv
    - link_angular_velocities: List[np.ndarray] # 连杆角速度 ww

    # 坐标变换矩阵
    - transform_matrices: List[np.ndarray]  # 坐标变换矩阵 AA

    # 末端执行器
    - end_effector_positions: List[np.ndarray]
    - end_effector_orientations: List[np.ndarray]

    # 力和力矩
    - base_force: np.ndarray               # 基座力 F0
    - base_torque: np.ndarray              # 基座力矩 T0
    - joint_torques: np.ndarray            # 关节力矩 tau
    - external_forces: List[np.ndarray]    # 外部力 Fe
    - external_torques: List[np.ndarray]   # 外部力矩 Te
```

### 2. 动力学计算层 (spacedyn/dynamics)

#### 2.1 坐标变换 (transformations.py)
```python
class CoordinateTransforms:
    """坐标变换计算"""

    @staticmethod
    def calc_aa(lp: ModelParameters, sv: SpaceDynState) -> SpaceDynState:
        """计算坐标变换矩阵 AA"""

    @staticmethod
    def rpy2dc(rpy: np.ndarray) -> np.ndarray:
        """Roll-Pitch-Yaw 到方向余弦矩阵"""

    @staticmethod
    def dc2rpy(dc: np.ndarray) -> np.ndarray:
        """方向余弦矩阵到 Roll-Pitch-Yaw"""

    @staticmethod
    def qtn2dc(qtn: np.ndarray) -> np.ndarray:
        """四元数到方向余弦矩阵"""

    @staticmethod
    def dc2qtn(dc: np.ndarray) -> np.ndarray:
        """方向余弦矩阵到四元数"""

    @staticmethod
    def w2dQtn(qtn: np.ndarray, w: np.ndarray) -> np.ndarray:
        """角速度到四元数导数"""
```

#### 2.2 运动学 (kinematics.py)
```python
class Kinematics:
    """运动学计算"""

    @staticmethod
    def calc_pos(lp: ModelParameters, sv: SpaceDynState) -> SpaceDynState:
        """计算各连杆位置 RR"""

    @staticmethod
    def calc_vel(lp: ModelParameters, sv: SpaceDynState) -> SpaceDynState:
        """计算各连杆速度 vv 和 ww"""

    @staticmethod
    def f_kin_e(lp: ModelParameters, sv: SpaceDynState,
               joints: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        """前向运动学 - 计算末端执行器位置和姿态"""

    @staticmethod
    def calc_je(lp: ModelParameters, sv: SpaceDynState,
                joints: List[int]) -> np.ndarray:
        """计算雅可比矩阵"""

    @staticmethod
    def i_kine(lp: ModelParameters, sv: SpaceDynState,
               target_pos: np.ndarray, target_ori: np.ndarray,
               joints: List[int]) -> np.ndarray:
        """逆运动学求解"""
```

#### 2.3 动力学 (dynamics.py)
```python
class Dynamics:
    """动力学计算"""

    @staticmethod
    def calc_hh(lp: ModelParameters, sv: SpaceDynState) -> np.ndarray:
        """计算惯性矩阵 HH"""

    @staticmethod
    def r_ne(lp: ModelParameters, sv: SpaceDynState) -> Tuple[np.ndarray, ...]:
        """RNE 递归牛顿-欧拉逆动力学"""

    @staticmethod
    def f_dyn(lp: ModelParameters, sv: SpaceDynState,
              gravity: np.ndarray = np.array([0, 0, 0])) -> SpaceDynState:
        """前向动力学 - 计算加速度"""

    @staticmethod
    def f_dyn_rk(lp: ModelParameters, sv: SpaceDynState, dt: float,
                 gravity: np.ndarray) -> SpaceDynState:
        """前向动力学 - Runge-Kutta 积分"""

    @staticmethod
    def int_eu(sv: SpaceDynState, dt: float) -> SpaceDynState:
        """欧拉积分"""

    @staticmethod
    def int_sr(sv: SpaceDynState, dt: float) -> SpaceDynState:
        """四阶龙格-库塔积分"""
```

#### 2.4 工具函数 (utils.py)
```python
def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """向量叉积"""

def tilde(v: np.ndarray) -> np.ndarray:
    """向量叉积的反对称矩阵"""

def calc_acc(lp: ModelParameters, sv: SpaceDynState) -> np.ndarray:
    """计算关节加速度"""
```

### 3. MuJoCo 集成层 (spacedyn/mujoco_wrapper)

#### 3.1 模型构建器 (model_builder.py)
```python
class MujocoModelBuilder:
    """从 SpaceDyn 参数构建 MuJoCo 模型"""

    def __init__(self, lp: ModelParameters):
        pass

    def build_model(self) -> mujoco.MjModel:
        """构建 MuJoCo 模型"""

    def add_link(self, link_idx: int, parent_idx: int,
                 joint_type: str, params: dict):
        """添加连杆到模型"""

    def add_joint(self, link_idx: int, joint_type: str,
                  axis: np.ndarray, position: np.ndarray):
        """添加关节到模型"""

    def add_sensors(self):
        """添加传感器（陀螺仪、星敏感器等）"""

    def add_actuators(self):
        """添加执行器（飞轮、推力器等）"""
```

#### 3.2 仿真器 (simulator.py)
```python
class MujocoSimulator:
    """MuJoCo 仿真器封装"""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.data = mujoco.MjData(model)

    def reset(self, initial_state: SpaceDynState = None):
        """重置仿真状态"""

    def step(self, control_input: np.ndarray = None) -> SpaceDynState:
        """执行单步仿真"""

    def get_state(self) -> SpaceDynState:
        """获取当前状态"""

    def set_state(self, sv: SpaceDynState):
        """设置当前状态"""

    def forward(self):
        """前向运动学计算"""

    def inverse(self):
        """逆动力学计算"""
```

#### 3.3 Gym 环境接口 (environment.py)
```python
import gymnasium as gym
from gymnasium import spaces

class SpaceDynEnv(gym.Env):
    """OpenAI Gym 兼容的环境接口"""

    def __init__(self, model: mujoco.MjModel):
        self.simulator = MujocoSimulator(model)
        self.action_space = spaces.Box(...)
        self.observation_space = spaces.Box(...)

    def step(self, action):
        """执行动作"""
        state = self.simulator.step(action)
        reward = self._compute_reward(state)
        done = self._check_done(state)
        info = self._get_info(state)
        return state, reward, done, False, info

    def reset(self, seed=None, options=None):
        """重置环境"""

    def render(self):
        """渲染环境"""
```

### 4. 控制算法层 (spacedyn/control)

#### 4.1 经典控制器 (classical.py)
```python
class PIDController:
    """PID 控制器"""
    def __init__(self, kp: float, ki: float, kd: float)
    def control(self, error, error_dot) -> np.ndarray

class LQRController:
    """线性二次调节器"""
    def __init__(self, A, B, Q, R)
    def control(self, state, target_state) -> np.ndarray
```

#### 4.2 高级控制器 (advanced.py)
```python
class AdaptiveController:
    """自适应控制器"""

class RobustController:
    """鲁棒控制器"""

class MPCController:
    """模型预测控制器"""
```

### 5. 工具和实用程序 (spacedyn/utils)

#### 5.1 可视化 (visualization.py)
```python
def plot_trajectory(positions: np.ndarray, title: str = None):
    """绘制轨迹"""

def plot_attitude(orientations: List[np.ndarray]):
    """绘制姿态变化"""

def plot_joint_angles(angles: np.ndarray):
    """绘制关节角度"""

def animate_simulation(states: List[SpaceDynState]):
    """动画演示仿真过程"""
```

#### 5.2 数据处理 (data_processing.py)
```python
def save_state_history(history: List[SpaceDynState], filename: str):
    """保存状态历史"""

def load_state_history(filename: str) -> List[SpaceDynState]:
    """加载状态历史"""

def export_to_matlab(data: dict, filename: str):
    """导出为 MATLAB 格式（兼容原版）"""

def import_from_matlab(filename: str) -> dict:
    """从 MATLAB 格式导入"""
```

### 6. 示例和教程 (examples)

#### 6.1 基础示例
```
examples/
├── 01_single_body_dynamics.py      # 单体动力学
├── 02_space_robot_kinematics.py    # 空间机器人运动学
├── 03_forward_dynamics.py          # 前向动力学
├── 04_inverse_dynamics.py          # 逆动力学
├── 05_pid_attitude_control.py      # PID 姿态控制
└── 06_trajectory_tracking.py        # 轨迹跟踪
```

#### 6.2 高级示例
```
examples/
├── advanced/
│   ├── 01_orbital_dynamics.py       # 轨道动力学
│   ├── 02_deployment_dynamics.py    # 展开动力学
│   ├── 03_disturbance_analysis.py  # 扰动分析
│   ├── 04_maneuver_planning.py      # 机动规划
│   └── 05_multi_robot_coordination.py # 多机器人协调
```

#### 6.3 PyTorch 强化学习示例
```
examples/
├── rl/
│   ├── 01_dqn_attitude_control.py  # DQN 姿态控制
│   ├── 02_ppo_trajectory.py        # PPO 轨迹跟踪
│   ├── 03_sac_grasping.py          # SAC 抓取
│   ├── 04_tianshou_training.py     # Tianshou 框架训练
│   └── 05_transfer_learning.py     # 迁移学习
```

## 核心算法实现

### 1. 前向动力学 (Forward Dynamics)

基于 RNE (Recursive Newton-Euler) 算法实现：

```python
def f_dyn(lp: ModelParameters, sv: SpaceDynState,
          gravity: np.ndarray) -> SpaceDynState:
    """
    前向动力学计算

    算法步骤:
    1. 计算坐标变换矩阵 AA
    2. 计算位置向量 RR
    3. 计算惯性矩阵 HH
    4. 使用零加速度和零外力计算 RNE 得到 Force0
    5. 计算外力 Force_ex
    6. 求解线性方程组 HH * Acc = Force - Force0 + Force_ex
    7. 返回加速度 vd0, wd0, qdd
    """
    # 实现细节...
```

### 2. 坐标变换

```python
def calc_aa(lp: ModelParameters, sv: SpaceDynState) -> SpaceDynState:
    """
    计算每个连杆到惯性系的坐标变换矩阵

    对于每个连杆 i:
    - 如果 BB[i] == 0: AA[:, i*3-2:i*3] = A0 * rpy2dc(Qi[:, i])
    - 否则: AA[:, i*3-2:i*3] = AA[:, BB[i]*3-2:BB[i]*3] * rpy2dc(Qi[:, i])
    """
```

### 3. 位置计算

```python
def calc_pos(lp: ModelParameters, sv: SpaceDynState) -> SpaceDynState:
    """
    计算每个连杆的位置

    对于旋转关节:
    - RR[:, i] = RR[:, BB[i]] + A_BB * cc[:, BB[i], i] - A_i * cc[:, i, i]

    对于平移关节:
    - RR[:, i] = RR[:, BB[i]] + A_BB * cc[:, BB[i], i] +
                 A_i * (Ez * q[i] - cc[:, i, i])
    """
```

### 4. 速度计算

```python
def calc_vel(lp: ModelParameters, sv: SpaceDynState) -> SpaceDynState:
    """
    计算每个连杆的线速度和角速度

    对于旋转关节:
    - ww[:, i] = ww[:, BB[i]] + A_i * Ez * qd[i]
    - vv[:, i] = vv[:, BB[i]] + cross(ww[:, BB[i]], A_BB * cc[:, BB[i], i]) -
                 cross(ww[:, i], A_i * cc[:, i, i])

    对于平移关节:
    - ww[:, i] = ww[:, BB[i]]
    - vv[:, i] = vv[:, BB[i]] + cross(ww[:, BB[i]], A_BB * cc[:, BB[i], i]) -
                 cross(ww[:, i], A_i * cc[:, i, i]) +
                 cross(ww[:, i], A_i * Ez * q[i]) + A_i * Ez * qd[i]
    """
```

## MuJoCo 集成策略

### 1. 模型转换
- 从 SpaceDyn 参数定义自动生成 MuJoCo XML 模型
- 保持相同的动力学参数（质量、惯性、连接关系）
- 支持柔性体建模（太阳能帆板、天线等）

### 2. 传感器建模
```python
class Gyroscope:
    """陀螺仪传感器模型"""
    def measure(self, sv: SpaceDynState) -> np.ndarray:
        """测量角速度（添加噪声和偏置）"""

class StarSensor:
    """星敏感器传感器模型"""
    def measure(self, sv: SpaceDynState) -> np.ndarray:
        """测量姿态（添加噪声）"""

class Accelerometer:
    """加速度计传感器模型"""
    def measure(self, sv: SpaceDynState) -> np.ndarray:
        """测量线加速度（添加噪声）"""
```

### 3. 执行器建模
```python
class ReactionWheel:
    """反作用轮执行器模型"""
    def apply_torque(self, torque: float, dt: float):
        """施加力矩并更新动量"""

class Thruster:
    """推力器执行器模型"""
    def apply_force(self, force: np.ndarray, dt: float):
        """施加推力"""
```

## 性能优化

### 1. 数值计算优化
- 使用 NumPy 的向量化操作
- 关键路径使用 Numba JIT 编译
- 预计算不变项

### 2. 并行计算
- 支持多连杆并行计算
- GPU 加速（使用 PyTorch）

### 3. 内存优化
- 预分配数组，避免动态分配
- 使用内存视图

## 测试框架

### 1. 单元测试
```python
tests/
├── test_transformations.py
├── test_kinematics.py
├── test_dynamics.py
├── test_mujoco_wrapper.py
└── test_controllers.py
```

### 2. 验证测试
- 与原 MATLAB SpaceDyn 结果对比
- 与解析解对比（简单情况）
- 能量守恒验证
- 动量守恒验证

## 文档结构

### 1. 用户文档
```
docs/
├── user_guide.md              # 用户指南
├── api_reference.md           # API 参考
├── tutorials/
│   ├── tutorial_01_basic.md   # 基础教程
│   ├── tutorial_02_dynamics.md # 动力学教程
│   └── tutorial_03_control.md # 控制教程
└── examples/                  # 示例代码
```

### 2. 开发者文档
```
docs/
├── developer_guide.md         # 开发者指南
├── architecture.md            # 架构设计
├── algorithms.md              # 算法说明
└── contributing.md            # 贡献指南
```

## 依赖管理

### 核心依赖 (requirements.txt)
```
numpy>=1.21.0
scipy>=1.7.0
mujoco>=3.0.0
mujoco-python-viewer>=0.1.0
gymnasium>=0.29.0
matplotlib>=3.4.0
```

### 可选依赖 (requirements-optional.txt)
```
control>=0.9.0          # 控制系统工具箱
cvxpy>=1.3.0           # 凸优化（MPC）
numba>=0.56.0          # JIT 编译加速
torch>=1.13.0          # PyTorch 深度学习框架
tensorboard>=2.10.0    # 训练监控
```

### 开发依赖 (requirements-dev.txt)
```
pytest>=7.0.0
pytest-cov>=4.0.0
black>=22.0.0
flake8>=5.0.0
mypy>=1.0.0
sphinx>=5.0.0
```

## 项目结构

```
PySpaceDyn/
├── spacedyn/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── parameters.py
│   │   └── state.py
│   ├── dynamics/
│   │   ├── __init__.py
│   │   ├── transformations.py
│   │   ├── kinematics.py
│   │   ├── dynamics.py
│   │   └── utils.py
│   ├── mujoco_wrapper/
│   │   ├── __init__.py
│   │   ├── model_builder.py
│   │   ├── simulator.py
│   │   ├── sensors.py
│   │   ├── actuators.py
│   │   └── environment.py
│   ├── control/
│   │   ├── __init__.py
│   │   ├── classical.py
│   │   └── advanced.py
│   └── utils/
│       ├── __init__.py
│       ├── visualization.py
│       └── data_processing.py
├── examples/
├── tests/
├── docs/
├── models/
├── setup.py
├── requirements.txt
├── requirements-optional.txt
├── requirements-dev.txt
├── README.md
├── LICENSE
├── DESIGN.md
└── .gitignore
```

## 开发路线图

### Phase 1: 核心功能（MVP）
- [x] 设计文档完成
- [ ] 数据模型实现
- [ ] 运动学计算
- [ ] 动力学计算
- [ ] 基础示例

### Phase 2: MuJoCo 集成
- [ ] MuJoCo 模型构建器
- [ ] 仿真器封装
- [ ] 传感器和执行器模型

### Phase 3: 控制和 AI
- [ ] 经典控制器
- [ ] Gym 环境接口
- [ ] 强化学习示例

### Phase 4: 高级功能
- [ ] 轨道动力学
- [ ] 柔性体动力学
- [ ] 多机器人协调

### Phase 5: 优化和完善
- [ ] 性能优化
- [ ] 完整文档
- [ ] 广泛测试

## 与原 SpaceDyn 的兼容性

### API 对应关系

| SpaceDyn (MATLAB) | PySpaceDyn (Python) | 说明 |
|------------------|---------------------|------|
| `calc_aa` | `CoordinateTransforms.calc_aa` | 坐标变换矩阵 |
| `calc_pos` | `Kinematics.calc_pos` | 位置计算 |
| `calc_vel` | `Kinematics.calc_vel` | 速度计算 |
| `calc_hh` | `Dynamics.calc_hh` | 惯性矩阵 |
| `f_dyn` | `Dynamics.f_dyn` | 前向动力学 |
| `f_kin_e` | `Kinematics.f_kin_e` | 前向运动学 |
| `i_kine` | `Kinematics.i_kine` | 逆运动学 |
| `r_ne` | `Dynamics.r_ne` | RNE 逆动力学 |

### 参数格式转换
提供 MATLAB `.mat` 文件的导入/导出功能，方便迁移现有项目。

## 许可证

采用 MIT 许可证，允许自由使用、修改和分发。

## 贡献指南

欢迎社区贡献！请参考 `CONTRIBUTING.md` 了解详情。

## 联系方式

- 项目主页: [GitHub Repository]
- 问题报告: [GitHub Issues]
- 邮件: spacedyn-support@example.com
