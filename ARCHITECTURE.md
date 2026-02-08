# PySpaceDyn 架构设计

## 系统架构图

```
┌─────────────────────────────────────────────────────────────┐
│                        应用层                                │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
│  │ 示例程序  │  │ 教程     │  │ 测试     │  │ 用户应用  │   │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘   │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                     控制算法层                                 │
│  ┌──────────────────┐         ┌──────────────────┐          │
│  │  Classical       │         │  Advanced        │          │
│  │  - PID           │         │  - Adaptive      │          │
│  │  - LQR           │         │  - Robust        │          │
│  │  - PD            │         │  - MPC           │          │
│  └──────────────────┘         └──────────────────┘          │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   仿真引擎接口层                              │
│  ┌──────────────────────────────────────────────────────┐    │
│  │            MujocoSimulator                          │    │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐           │    │
│  │  │ 模型构建  │  │ 仿真循环  │  │ 状态管理  │           │    │
│  │  └──────────┘  └──────────┘  └──────────┘           │    │
│  └──────────────────────────────────────────────────────┘    │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐    │
│  │            SpaceDynEnv (Gym Interface)                 │    │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐           │    │
│  │  │ step()   │  │ reset()  │  │ render()  │           │    │
│  │  └──────────┘  └──────────┘  └──────────┘           │    │
│  └──────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                     动力学计算层                              │
│  ┌──────────────────────────────────────────────────────┐    │
│  │           CoordinateTransforms                       │    │
│  │  - calc_aa()      - rpy2dc()      - qtn2dc()         │    │
│  │  - dc2rpy()       - dc2qtn()      - w2dQtn()         │    │
│  └──────────────────────────────────────────────────────┘    │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐    │
│  │                Kinematics                              │    │
│  │  - calc_pos()     - calc_vel()    - f_kin_e()         │    │
│  │  - calc_je()      - i_kine()                         │    │
│  └──────────────────────────────────────────────────────┘    │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐    │
│  │                Dynamics                               │    │
│  │  - calc_hh()      - r_ne()        - f_dyn()           │    │
│  │  - f_dyn_rk()    - int_eu()      - int_sr()          │    │
│  └──────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                     数据模型层                                │
│  ┌──────────────────────────────────────────────────────┐    │
│  │           ModelParameters                             │    │
│  │  - LinkParameters  - JointParameters  - Topology     │    │
│  └──────────────────────────────────────────────────────┘    │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐    │
│  │            SpaceDynState                             │    │
│  │  - Base State    - Joint State   - Link State        │    │
│  │  - Forces/Torques - Transform Matrices               │    │
│  └──────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      MuJoCo 核心                             │
│  ┌──────────────────┐         ┌──────────────────┐          │
│  │  MjModel          │         │  MjData           │          │
│  │  - 物理模型       │         │  - 仿真状态       │          │
│  │  - 几何信息       │         │  - 传感器数据     │          │
│  └──────────────────┘         └──────────────────┘          │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      工具和可视化                             │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐      │
│  │ 绘图     │  │ 动画     │  │ 数据导出 │  │ 日志     │      │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘      │
└─────────────────────────────────────────────────────────────┘
```

## 模块详细设计

### 1. 数据模型层 (spacedyn/models)

#### 1.1 ModelParameters

**职责**: 存储系统的静态参数（不随时间变化）

**数据结构**:
```python
@dataclass
class LinkParameters:
    """连杆参数"""
    mass: float                    # 质量 [kg]
    inertia: np.ndarray           # 惯性张量 [kg·m²]
    center_of_mass: np.ndarray    # 质心位置 [m]
    length: float                 # 连杆长度 [m]

@dataclass
class JointParameters:
    """关节参数"""
    joint_type: str               # 'R'(旋转) or 'P'(平移)
    axis: np.ndarray              # 关节轴线向量
    position: np.ndarray          # 关节位置 [m]
    limits: Tuple[float, float]    # 关节角度/位置限制

@dataclass
class ModelParameters:
    """完整模型参数"""
    num_links: int
    link_params: List[LinkParameters]
    joint_params: List[JointParameters]
    connectivity: np.ndarray      # BB: 连接关系
    end_effectors: List[int]       # EE: 末端执行器
    base_params: LinkParameters    # 基座参数
```

#### 1.2 SpaceDynState

**职责**: 存储系统的动态状态（随时间变化）

**数据结构**:
```python
class SpaceDynState:
    """系统状态变量"""

    # 基座状态
    base_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    base_orientation: np.ndarray = field(default_factory=lambda: np.eye(3))
    base_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    base_angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    base_quaternion: np.ndarray = field(default_factory=lambda: np.array([1, 0, 0, 0]))

    # 关节状态
    joint_angles: np.ndarray = field(default_factory=lambda: np.array([]))
    joint_velocities: np.ndarray = field(default_factory=lambda: np.array([]))
    joint_accelerations: np.ndarray = field(default_factory=lambda: np.array([]))

    # 连杆状态
    link_positions: List[np.ndarray] = field(default_factory=list)
    link_velocities: List[np.ndarray] = field(default_factory=list)
    link_angular_velocities: List[np.ndarray] = field(default_factory=list)

    # 坐标变换
    transform_matrices: List[np.ndarray] = field(default_factory=list)

    # 末端执行器
    end_effector_positions: List[np.ndarray] = field(default_factory=list)
    end_effector_orientations: List[np.ndarray] = field(default_factory=list)

    # 力和力矩
    base_force: np.ndarray = field(default_factory=lambda: np.zeros(3))
    base_torque: np.ndarray = field(default_factory=lambda: np.zeros(3))
    joint_torques: np.ndarray = field(default_factory=lambda: np.array([]))
    external_forces: List[np.ndarray] = field(default_factory=list)
    external_torques: List[np.ndarray] = field(default_factory=list)

    def __post_init__(self):
        """初始化后处理"""
        if len(self.joint_angles) == 0:
            self.joint_angles = np.array([])
            self.joint_velocities = np.array([])
            self.joint_accelerations = np.array([])
```

### 2. 动力学计算层

#### 2.1 CoordinateTransforms

**算法流程**:

```
calc_aa(lp, sv):
    for i in 1 to num_links:
        if BB[i] == 0:
            AA[:, i*3-2:i*3] = A0 * rpy2dc(Qi[:, i])
        else:
            AA[:, i*3-2:i*3] = AA[:, BB[i]*3-2:BB[i]*3] * rpy2dc(Qi[:, i])
    return sv
```

**关键函数**:
```python
@staticmethod
def rpy2dc(rpy: np.ndarray) -> np.ndarray:
    """
    Roll-Pitch-Yaw 到方向余弦矩阵

    输入: rpy = [roll, pitch, yaw] [弧度]
    输出: 3x3 方向余弦矩阵
    """
    roll, pitch, yaw = rpy

    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)]
    ])

    Ry = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0, 1, 0],
        [-np.sin(pitch), 0, np.cos(pitch)]
    ])

    Rz = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1]
    ])

    return Rz @ Ry @ Rx

@staticmethod
def qtn2dc(qtn: np.ndarray) -> np.ndarray:
    """
    四元数到方向余弦矩阵

    输入: qtn = [q0, q1, q2, q3]
    输出: 3x3 方向余弦矩阵
    """
    q0, q1, q2, q3 = qtn

    return np.array([
        [1 - 2*(q2**2 + q3**2), 2*(q1*q2 - q0*q3), 2*(q1*q3 + q0*q2)],
        [2*(q1*q2 + q0*q3), 1 - 2*(q1**2 + q3**2), 2*(q2*q3 - q0*q1)],
        [2*(q1*q3 - q0*q2), 2*(q2*q3 + q0*q1), 1 - 2*(q1**2 + q2**2)]
    ])
```

#### 2.2 Kinematics

**calc_pos 算法流程**:

```
calc_pos(lp, sv):
    for i in 1 to num_links:
        A_I_i = AA[:, i*3-2:i*3]

        if BB[i] == 0:
            # 连接到基座
            if J_type[i] == 'R':  # 旋转关节
                RR[:, i] = R0 + A0 * c0[:, i] - A_I_i * cc[:, i, i]
            else:  # 平移关节
                RR[:, i] = R0 + A0 * c0[:, i] + A_I_i * (Ez * q[i] - cc[:, i, i])
        else:
            # 连接到其他连杆
            A_I_BB = AA[:, BB[i]*3-2:BB[i]*3]

            if J_type[i] == 'R':
                RR[:, i] = RR[:, BB[i]] + A_I_BB * cc[:, BB[i], i] - A_I_i * cc[:, i, i]
            else:
                RR[:, i] = RR[:, BB[i]] + A_I_BB * cc[:, BB[i], i] +
                          A_I_i * (Ez * q[i] - cc[:, i, i])
    return sv
```

**calc_vel 算法流程**:

```
calc_vel(lp, sv):
    for i in 1 to num_links:
        A_I_i = AA[:, i*3-2:i*3]

        if BB[i] == 0:
            if J_type[i] == 'R':
                ww[:, i] = w0 + A_I_i * Ez * qd[i]
                vv[:, i] = v0 + cross(w0, A0 * c0[:, i]) -
                          cross(ww[:, i], A_I_i * cc[:, i, i])
            else:
                ww[:, i] = w0
                vv[:, i] = v0 + cross(w0, A0 * c0[:, i]) -
                          cross(ww[:, i], A_I_i * cc[:, i, i]) +
                          cross(ww[:, i], A_I_i * Ez * q[i]) + A_I_i * Ez * qd[i]
        else:
            A_I_BB = AA[:, BB[i]*3-2:BB[i]*3]

            if J_type[i] == 'R':
                ww[:, i] = ww[:, BB[i]] + A_I_i * Ez * qd[i]
                vv[:, i] = vv[:, BB[i]] + cross(ww[:, BB[i]], A_I_BB * cc[:, BB[i], i]) -
                          cross(ww[:, i], A_I_i * cc[:, i, i])
            else:
                ww[:, i] = ww[:, BB[i]]
                vv[:, i] = vv[:, BB[i]] + cross(ww[:, BB[i]], A_I_BB * cc[:, BB[i], i]) -
                          cross(ww[:, i], A_I_i * cc[:, i, i]) +
                          cross(ww[:, i], A_I_i * Ez * q[i]) + A_I_i * Ez * qd[i]
    return sv
```

#### 2.3 Dynamics

**f_dyn 算法流程**:

```
f_dyn(lp, sv, gravity):
    # 步骤 1: 计算坐标变换矩阵
    sv = calc_aa(lp, sv)

    # 步骤 2: 计算位置向量
    sv = calc_pos(lp, sv)

    # 步骤 3: 计算惯性矩阵 HH
    HH = calc_hh(lp, sv)

    # 步骤 4: 计算速度相关项 Force0
    # 使用零加速度和零外力计算 RNE
    vd0_tmp = sv.vd0
    wd0_tmp = sv.wd0
    qdd_tmp = sv.qdd
    Fe_tmp = sv.Fe
    Te_tmp = sv.Te

    sv.vd0 = zeros(3)
    sv.wd0 = zeros(3)
    sv.qdd = zeros(num_q)
    sv.Fe = zeros(3, num_q)
    sv.Te = zeros(3, num_q)

    Force0 = r_ne(lp, sv)

    # 恢复原始值
    sv.vd0 = vd0_tmp
    sv.wd0 = wd0_tmp
    sv.qdd = qdd_tmp
    sv.Fe = Fe_tmp
    sv.Te = Te_tmp

    # 步骤 5: 计算外力 Force_ex
    Force = zeros(6 + num_q)
    Force_ex = zeros(6 + num_q)

    Force[1:3] = sv.F0
    Force[4:6] = sv.T0

    if num_q > 0:
        Force[7:6+num_q] = sv.tau

        # 计算末端执行器外力对广义坐标的影响
        Fx = zeros(3)
        Tx = zeros(3)
        taux = zeros(num_q)

        for i in 1 to num_q:
            if EE[i] == 1:
                joints = j_num(lp, num_e)
                JJ_tx_i, JJ_rx_i = calc_je(lp, sv, joints)

                A_I_i = AA[:, i*3-2:i*3]
                Re0i = RR[:, i] - R0 + A_I_i * ce[:, i]

                Me_i = [[E3, O3],
                       [tilde(Re0i), E3],
                       [JJ_tx_i.T, JJ_rx_i.T]]

                F_ex = Me_i @ [Fe_tmp[:, i]; Te_tmp[:, i]]

                Fx += F_ex[1:3]
                Tx += F_ex[4:6]
                taux += F_ex[7:6+num_q]

    Force_ex[1:3] = Fx
    Force_ex[4:6] = Tx
    Force_ex[7:6+num_q] = taux

    # 步骤 6: 求解加速度
    a_Force = Force - Force0 + Force_ex
    Acc = HH \ a_Force

    vd0_tmp = Acc[1:3]
    wd0_tmp = Acc[4:6]
    qdd_tmp = Acc[7:6+num_q]

    sv.vd0 = vd0_tmp
    sv.wd0 = wd0_tmp
    sv.qdd = qdd_tmp

    return sv
```

### 3. MuJoCo 集成层

#### 3.1 MujocoModelBuilder

**设计要点**:

1. **自动生成 XML**: 从 ModelParameters 自动生成 MuJoCo XML 文件
2. **保持动力学一致性**: 确保质量、惯性和几何参数一致
3. **支持自定义**: 允许用户添加自定义组件

**XML 生成模板**:

```xml
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <!-- 基座 -->
    <body name="base" pos="0 0 0">
      <geom type="box" size="{base_size}" mass="{base_mass}"/>
      <!-- 关节和连杆 -->
      {joints_and_links}
    </body>
  </worldbody>

  <!-- 执行器 -->
  <actuator>
    {actuators}
  </actuator>

  <!-- 传感器 -->
  <sensor>
    {sensors}
  </sensor>
</mujoco>
```

#### 3.2 MujocoSimulator

**状态同步机制**:

```
SpaceDynState -> MjData -> SpaceDynState
     ↓                ↓                  ↑
  自定义格式    MuJoCo内部格式      自定义格式
```

**关键方法**:

```python
class MujocoSimulator:
    def step(self, control_input: np.ndarray = None) -> SpaceDynState:
        """
        执行单步仿真

        参数:
            control_input: 关节力矩或控制指令

        返回:
            更新后的 SpaceDynState
        """
        # 设置控制输入
        if control_input is not None:
            self.data.ctrl = control_input

        # 执行 MuJoCo 仿真步
        mujoco.mj_step(self.model, self.data)

        # 转换回 SpaceDynState
        return self._mjdata_to_state()

    def _mjdata_to_state(self) -> SpaceDynState:
        """将 MjData 转换为 SpaceDynState"""
        state = SpaceDynState()

        # 基座状态
        state.base_position = self.data.qpos[:3]
        state.base_velocity = self.data.qvel[:3]

        # 从四元数转换为方向余弦矩阵
        quat = self.data.qpos[3:7]
        state.base_orientation = self.qtn2dc(quat)

        # 关节状态
        state.joint_angles = self.data.qpos[7:]
        state.joint_velocities = self.data.qvel[6:]

        # 计算连杆位置和速度
        self.forward()  # 触发前向运动学计算
        state = Kinematics.calc_pos(self.model_params, state)
        state = Kinematics.calc_vel(self.model_params, state)

        return state

    def _state_to_mjdata(self, state: SpaceDynState):
        """将 SpaceDynState 转换为 MjData"""
        # 基座状态
        self.data.qpos[:3] = state.base_position
        self.data.qpos[3:7] = state.base_quaternion
        self.data.qvel[:3] = state.base_velocity
        self.data.qvel[3:6] = state.base_angular_velocity

        # 关节状态
        self.data.qpos[7:] = state.joint_angles
        self.data.qvel[6:] = state.joint_velocities
```

### 4. 控制算法层

#### 4.1 PIDController

```python
class PIDController:
    def __init__(self, kp: float, ki: float, kd: float,
                 output_limits: Tuple[float, float] = None):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limits = output_limits

        self.integral = 0
        self.prev_error = 0

    def control(self, error: np.ndarray, error_dot: np.ndarray = None,
                dt: float = None) -> np.ndarray:
        """
        PID 控制

        参数:
            error: 误差向量
            error_dot: 误差导数（可选，如果为 None 则数值计算）
            dt: 时间步长（用于数值微分/积分）

        返回:
            控制输出
        """
        # 比例项
        p_term = self.kp * error

        # 积分项
        if dt is not None:
            self.integral += error * dt
        i_term = self.ki * self.integral

        # 微分项
        if error_dot is not None:
            d_term = self.kd * error_dot
        elif dt is not None:
            d_term = self.kd * (error - self.prev_error) / dt
            self.prev_error = error
        else:
            d_term = np.zeros_like(error)

        output = p_term + i_term + d_term

        # 输出限幅
        if self.output_limits is not None:
            output = np.clip(output, self.output_limits[0], self.output_limits[1])

        return output

    def reset(self):
        """重置控制器状态"""
        self.integral = 0
        self.prev_error = 0
```

#### 4.2 LQRController

```python
class LQRController:
    def __init__(self, A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray):
        """
        线性二次调节器

        参数:
            A: 状态矩阵
            B: 控制矩阵
            Q: 状态代价矩阵
            R: 控制代价矩阵
        """
        self.A = A
        self.B = B
        self.Q = Q
        self.R = R

        # 求解 Riccati 方程
        self.P = self._solve_riccati()
        self.K = -np.linalg.inv(R) @ B.T @ self.P

    def _solve_riccati(self) -> np.ndarray:
        """求解代数 Riccati 方程"""
        from scipy.linalg import solve_continuous_are
        return solve_continuous_are(self.A, self.B, self.Q, self.R)

    def control(self, state: np.ndarray, target_state: np.ndarray = None) -> np.ndarray:
        """
        LQR 控制

        参数:
            state: 当前状态
            target_state: 目标状态（默认为零）

        返回:
            控制输入
        """
        if target_state is not None:
            error = state - target_state
        else:
            error = state

        return self.K @ error
```

### 5. Gym 环境接口

#### 5.1 SpaceDynEnv

```python
import gymnasium as gym
from gymnasium import spaces
import torch

class SpaceDynEnv(gym.Env):
    """OpenAI Gym 兼容的环境接口（PyTorch 友好）"""

    metadata = {'render_modes': ['human', 'rgb_array']}

    def __init__(self, model: mujoco.MjModel, render_mode: str = None):
        super().__init__()
        self.model = model
        self.simulator = MujocoSimulator(model)
        self.render_mode = render_mode

        # 定义动作空间（关节力矩）
        self.action_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.model.nu,),
            dtype=np.float64
        )

        # 定义观测空间（完整状态）
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.model.nq + self.model.nv,),
            dtype=np.float64
        )

        self.viewer = None
        self.camera = None

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """执行一步仿真"""
        # 应用控制
        state = self.simulator.step(action)

        # 计算奖励（根据具体任务定义）
        reward = self._compute_reward(state)

        # 判断是否终止
        terminated, truncated = self._check_done(state)

        # 额外信息
        info = {
            'base_position': state.base_position,
            'base_orientation': state.base_orientation,
            'joint_angles': state.joint_angles,
        }

        obs = self._get_observation(state)

        return obs, reward, terminated, truncated, info

    def reset(self, seed: int = None, options: dict = None) -> Tuple[np.ndarray, dict]:
        """重置环境"""
        super().reset(seed=seed)

        if options is not None and 'initial_state' in options:
            self.simulator.set_state(options['initial_state'])
        else:
            self.simulator.reset()

        obs = self._get_observation(self.simulator.get_state())

        return obs, {}

    def _get_observation(self, state: SpaceDynState) -> np.ndarray:
        """获取观测向量"""
        return np.concatenate([
            state.base_position,
            state.base_quaternion,
            state.base_velocity,
            state.base_angular_velocity,
            state.joint_angles,
            state.joint_velocities,
        ])

    def _compute_reward(self, state: SpaceDynState) -> float:
        """计算奖励（子类实现）"""
        raise NotImplementedError

    def _check_done(self, state: SpaceDynState) -> Tuple[bool, bool]:
        """判断是否终止（子类实现）"""
        raise NotImplementedError

    def render(self):
        """渲染环境"""
        if self.render_mode == 'human':
            self._render_human()
        elif self.render_mode == 'rgb_array':
            return self._render_rgb_array()

    def close(self):
        """清理资源"""
        if self.viewer is not None:
            self.viewer.close()
```

## 性能优化策略

### 1. 数值计算优化

```python
# 使用 Numba JIT 加速关键函数
from numba import jit

@jit(nopython=True)
def calc_aa_fast(lp, sv, Ez):
    """JIT 编译的坐标变换计算"""
    num_q = lp.num_q
    BB = lp.BB
    Qi = lp.Qi
    AA = sv.AA
    A0 = sv.A0

    for i in range(num_q):
        if BB[i] == 0:
            AA[:, i*3:i*3+3] = A0 @ rpy2dc_fast(Qi[:, i])
        else:
            AA[:, i*3:i*3+3] = AA[:, BB[i]*3:BB[i]*3+3] @ rpy2dc_fast(Qi[:, i])

    return AA

@jit(nopython=True)
def rpy2dc_fast(rpy):
    """JIT 编译的 RPY 到 DC 转换"""
    roll, pitch, yaw = rpy
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    return np.array([
        [cy*cp, -sy*cr+cy*sp*sr, sy*sr+cy*sp*cr],
        [sy*cp, cy*cr+sy*sp*sr, -cy*sr+sy*sp*cr],
        [-sp, cp*sr, cp*cr]
    ])
```

### 2. 内存预分配

```python
class SpaceDynState:
    """优化后的状态类 - 使用预分配"""

    def __init__(self, num_links: int, num_joints: int):
        # 预分配数组
        self.base_position = np.zeros(3)
        self.base_orientation = np.eye(3)
        self.base_velocity = np.zeros(3)
        self.base_angular_velocity = np.zeros(3)
        self.base_quaternion = np.array([1, 0, 0, 0])

        self.joint_angles = np.zeros(num_joints)
        self.joint_velocities = np.zeros(num_joints)
        self.joint_accelerations = np.zeros(num_joints)

        # 使用列表存储可变长度的连杆数据
        self.link_positions = [np.zeros(3) for _ in range(num_links)]
        self.link_velocities = [np.zeros(3) for _ in range(num_links)]
        self.link_angular_velocities = [np.zeros(3) for _ in range(num_links)]

        self.transform_matrices = [np.eye(3) for _ in range(num_links)]
```

### 3. 向量化操作

```python
# 向量化的叉积计算
def cross_vectors(a, b):
    """
    向量化的叉积计算
    a, b: (N, 3) 数组
    返回: (N, 3) 数组
    """
    return np.cross(a, b)

# 批量坐标变换
def batch_transform(positions, orientations):
    """
    批量坐标变换
    positions: (N, 3)
    orientations: (N, 3, 3)
    """
    return np.einsum('nij,nj->ni', orientations, positions)
```

## 测试策略

### 1. 单元测试

```python
import pytest

def test_rpy2dc():
    """测试 RPY 到 DC 转换"""
    rpy = np.array([0, 0, 0])
    dc = CoordinateTransforms.rpy2dc(rpy)
    expected = np.eye(3)
    np.testing.assert_allclose(dc, expected)

def test_qtn2dc():
    """测试四元数到 DC 转换"""
    qtn = np.array([1, 0, 0, 0])
    dc = CoordinateTransforms.qtn2dc(qtn)
    expected = np.eye(3)
    np.testing.assert_allclose(dc, expected)

def test_forward_kinematics():
    """测试前向运动学"""
    # 创建简单的 2 连杆模型
    lp = create_simple_2link_model()
    sv = SpaceDynState()

    # 设置关节角度
    sv.joint_angles = np.array([np.pi/4, -np.pi/4])

    # 计算前向运动学
    pos, ori = Kinematics.f_kin_e(lp, sv, [1, 2])

    # 验证结果
    assert pos.shape == (3,)
    assert ori.shape == (3, 3)
```

### 2. 验证测试

```python
def test_compare_with_matlab_spacedyn():
    """与 MATLAB SpaceDyn 结果对比"""
    # 加载测试数据（从 MATLAB SpaceDyn 导出）
    matlab_results = loadmat('test_data.mat')

    # 使用相同参数初始化 PySpaceDyn
    lp = load_model_from_matlab('model_parameters.mat')
    sv = SpaceDynState()
    sv.joint_angles = matlab_results['q']

    # 计算前向动力学
    sv = Dynamics.f_dyn(lp, sv, np.array([0, 0, 0]))

    # 对比结果
    np.testing.assert_allclose(sv.joint_accelerations,
                               matlab_results['qdd'],
                               rtol=1e-5)
```

### 3. 物理验证

```python
def test_energy_conservation():
    """测试能量守恒"""
    lp = create_free_flying_robot()
    sv = SpaceDynState()
    sv.base_velocity = np.array([0.1, 0, 0])

    # 计算初始能量
    E0 = compute_total_energy(lp, sv)

    # 仿真一段时间（无外力）
    dt = 0.001
    for _ in range(1000):
        sv = Dynamics.f_dyn_rk(lp, sv, dt, np.array([0, 0, 0]))

    # 计算最终能量
    Ef = compute_total_energy(lp, sv)

    # 验证能量守恒
    np.testing.assert_allclose(E0, Ef, rtol=1e-3)

def test_momentum_conservation():
    """测试动量守恒"""
    lp = create_free_flying_robot()
    sv = SpaceDynState()

    # 计算初始动量
    P0 = compute_linear_momentum(lp, sv)
    L0 = compute_angular_momentum(lp, sv)

    # 仿真一段时间（无外力）
    dt = 0.001
    for _ in range(1000):
        sv = Dynamics.f_dyn_rk(lp, sv, dt, np.array([0, 0, 0]))

    # 计算最终动量
    Pf = compute_linear_momentum(lp, sv)
    Lf = compute_angular_momentum(lp, sv)

    # 验证动量守恒
    np.testing.assert_allclose(P0, Pf, rtol=1e-5)
    np.testing.assert_allclose(L0, Lf, rtol=1e-5)
```

## 扩展性设计

### 1. 插件系统

```python
class Plugin:
    """插件基类"""

    def on_simulation_step(self, sim: MujocoSimulator):
        """仿真步回调"""
        pass

    def on_reset(self, sim: MujocoSimulator):
        """重置回调"""
        pass

class GravityCompensationPlugin(Plugin):
    """重力补偿插件"""

    def on_simulation_step(self, sim: MujocoSimulator):
        state = sim.get_state()
        # 计算重力补偿力矩
        tau_gc = compute_gravity_compensation(sim.model_params, state)
        # 应用到控制输入
        sim.data.ctrl += tau_gc

class DisturbancePlugin(Plugin):
    """扰动插件"""

    def __init__(self, disturbance_force: np.ndarray):
        self.disturbance_force = disturbance_force

    def on_simulation_step(self, sim: MujocoSimulator):
        # 应用扰动力
        sim.data.xfrc = np.zeros((sim.model.nbody, 6))
        sim.data.xfrc[0, :3] = self.disturbance_force
```

### 2. 自定义关节类型

```python
class JointType:
    """关节类型基类"""

    def compute_jacobian(self, state: SpaceDynState, link_idx: int) -> np.ndarray:
        """计算雅可比矩阵"""
        raise NotImplementedError

    def compute_velocity(self, state: SpaceDynState, link_idx: int) -> np.ndarray:
        """计算速度"""
        raise NotImplementedError

class RevoluteJoint(JointType):
    """旋转关节"""

    def compute_jacobian(self, state: SpaceDynState, link_idx: int) -> np.ndarray:
        # 实现旋转关节雅可比计算
        pass

class PrismaticJoint(JointType):
    """平移关节"""

    def compute_jacobian(self, state: SpaceDynState, link_idx: int) -> np.ndarray:
        # 实现平移关节雅可比计算
        pass

class CustomJoint(JointType):
    """自定义关节类型"""

    def __init__(self, custom_func):
        self.custom_func = custom_func

    def compute_jacobian(self, state: SpaceDynState, link_idx: int) -> np.ndarray:
        return self.custom_func(state, link_idx)
```

## 总结

PySpaceDyn 的架构设计遵循以下原则：

1. **模块化**: 每个模块职责清晰，易于维护和扩展
2. **可测试性**: 支持单元测试、集成测试和验证测试
3. **性能**: 使用 JIT 编译、向量化操作和内存优化
4. **兼容性**: API 设计与原 SpaceDyn 保持一致
5. **AI 友好**: 原生支持强化学习框架

该架构为航天器动力学仿真提供了一个强大、灵活且易于使用的平台。
