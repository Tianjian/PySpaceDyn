# PySpaceDyn 空间机器人仿真系统 - 详细设计路线图

## 文档版本信息
- **版本**: 1.0
- **创建日期**: 2026年2月
- **状态**: 计划阶段

---

## 目录
1. [项目概述](#项目概述)
2. [现有成果分析](#现有成果分析)
3. [总体架构设计](#总体架构设计)
4. [核心模块设计](#核心模块设计)
5. [实施计划](#实施计划)
6. [测试与验证](#测试与验证)
7. [技术挑战与解决方案](#技术挑战与解决方案)

---

## 项目概述

### 目标
构建一个完整的基于MuJoCo的空间机器人/卫星动力学仿真演示系统，支持：
- 带有大型太阳翼的空间机器人建模
- 轨道-姿态-机械臂耦合动力学仿真
- 典型空间操作任务（抓取、部署、维护）
- 3D实时可视化

### 系统特性
- **物理保真度**: 微重力环境下的多体动力学
- **柔性体建模**: 太阳翼的振动和变形
- **耦合动力学**: 轨道、姿态、机械臂的动态耦合
- **操作场景**: 抓取、捕获、组装、维护等典型任务
- **可视化支持**: MuJoCo 3D渲染、轨迹、传感器数据

---

## 现有成果分析

### Phase 1: 核心动力学 ✅ 已完成

#### 已有模块
| 模块 | 文件 | 功能 | 利用方式 |
|------|------|------|---------|
| `LinkParameters` | `models/parameters.py` | 连杆参数 | 直接使用，用于定义太阳翼面板 |
| `JointParameters` | `models/parameters.py` | 关节参数 | 直接使用，用于折叠关节和机械臂 |
| `ModelParameters` | `models/parameters.py` | 完整模型 | 扩展，添加太阳翼和柔性体支持 |
| `SpaceDynState` | `models/state.py` | 系统状态 | 扩展，添加太阳翼部署角度和模态坐标 |
| `CoordinateTransforms` | `dynamics/transforms.py` | 坐标变换 | 直接使用，用于ECI与本体坐标转换 |
| `Kinematics` | `dynamics/kinematics.py` | 运动学 | 直接使用，用于机械臂运动学 |
| `Dynamics` | `dynamics/dynamics.py` | 动力学 | 扩展，添加柔性体耦合 |

#### 利用方案
```python
# 直接使用
from spacedyn import LinkParameters, JointParameters, ModelParameters
from spacedyn import CoordinateTransforms, Kinematics, Dynamics

# 扩展 ModelParameters
class EnhancedModelParameters(ModelParameters):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 新增字段
        self.solar_wings = []  # SolarWingConfig 列表
        self.flexible_bodies = []  # FlexibleBody 列表
        self.arm_config = None  # 机器人臂配置
```

---

### Phase 2: MuJoCo集成 ✅ 已完成

#### 已有模块
| 模块 | 文件 | 功能 | 利用方式 |
|------|------|------|---------|
| `MujocoModelBuilder` | `mujoco/builder.py` | XML构建 | 扩展，添加太阳翼和柔性体支持 |
| `MujocoSimulator` | `mujoco/simulator.py` | 仿真循环 | 扩展，添加轨道-姿态耦合 |
| `Gyroscope` | `mujoco/sensors.py` | 陀螺仪 | 直接使用，用于姿态反馈 |
| `StarSensor` | `mujoco/sensors.py` | 星敏感器 | 直接使用，用于绝对姿态 |
| `Accelerometer` | `mujoco/sensors.py` | 加速度计 | 直接使用，用于振动检测 |
| `Magnetometer` | `mujoco/sensors.py` | 磁强计 | 直接使用，用于磁控 |
| `ReactionWheel` | `mujoco/actuators.py` | 反作用轮 | 直接使用，用于姿态控制 |
| `Thruster` | `mujoco/actuators.py` | 推力器 | 直接使用，用于轨道机动 |
| `MagneticTorquer` | `mujoco/actuators.py` | 磁力矩器 | 直接使用，用于卸载 |

#### 利用方案
```python
# 继承扩展
from spacedyn.mujoco import MujocoModelBuilder, MujocoSimulator

class SolarArrayMujocoBuilder(MujocoModelBuilder):
    """扩展的MuJoCo构建器，支持太阳翼"""
    
    def _add_solar_wings(self):
        """添加太阳翼到MuJoCo模型"""
        for wing_config in self.model_params.solar_wings:
            wing_xml = self._build_solar_wing(wing_config)
            self.xml_parts.append(wing_xml)
    
    def _build_solar_wing(self, config):
        """构建单个太阳翼"""
        # 使用多体离散化方法
        # 每块面板分为多个小刚体
        # 用弹簧-阻尼器连接实现柔性
        pass

class OrbitalSimulator(MujocoSimulator):
    """扩展的仿真器，支持轨道-姿态耦合"""
    
    def __init__(self, model, data, orbit):
        super().__init__(model, data)
        self.orbit = orbit
        self.orbital_dynamics = OrbitalDynamics()
```

---

### Phase 3: 控制算法 ✅ 已完成

#### 已有模块
| 模块 | 文件 | 功能 | 利用方式 |
|------|------|------|---------|
| `PIDController` | `control/classical.py` | PID控制 | 直接使用，用于姿态和关节控制 |
| `PDController` | `control/classical.py` | PD控制 | 直接使用，用于阻抗控制 |
| `LQRController` | `control/classical.py` | LQR控制 | 直接使用，用于轨迹跟踪 |
| `FeedforwardController` | `control/classical.py` | 前馈控制 | 直接使用，用于重力补偿 |
| `AdaptiveController` | `control/advanced.py` | 自适应控制 | 利用，用于未知参数估计 |
| `RobustController` | `control/advanced.py` | 鲁棒控制 | 利用，用于柔性振动抑制 |
| `SpaceDynEnv` | `rl/environments.py` | RL环境 | 扩展，添加太阳翼和任务场景 |

#### 利用方案
```python
# 直接使用经典控制器
from spacedyn.control import PIDController, PDController, LQRController

# 组合使用
class DeploymentController:
    """太阳翼部署控制器"""
    
    def __init__(self):
        # 使用PD控制实现平滑展开
        self.position_ctrl = PDController(Kp=10.0, Kd=5.0)
        
        # 使用PID控制抑制振动
        self.vibration_ctrl = PIDController(Kp=100, Kd=20, Ki=0.1)
    
    def compute_torque(self, current_angle, target_angle, velocity):
        # 位置控制
        pos_torque = self.position_ctrl.compute(
            current_angle, target_angle, velocity
        )
        
        # 振动抑制
        vib_torque = self.vibration_ctrl.compute(0, 0, velocity)
        
        return pos_torque + vib_torque
```

---

### Phase 4: 高级功能 ✅ 已完成

#### 已有模块
| 模块 | 文件 | 功能 | 利用方式 |
|------|------|------|---------|
| `OrbitalDynamics` | `orbital/orbital_dynamics.py` | 轨道动力学 | 直接使用，用于轨道传播 |
| `AttitudeDynamics` | `orbital/attitude_dynamics.py` | 姿态动力学 | 直接使用，用于姿态传播 |
| `OrbitalElements` | `orbital/orbital_elements.py` | 轨道要素 | 直接使用，用于初始轨道定义 |
| `KeplerOrbit` | `orbital/kepler.py` | 开普勒轨道 | 直接使用，用于轨道传播 |
| `FlexibleBody` | `flexible/flexible_body.py` | 柔性体 | 直接使用，用于太阳翼柔性建模 |
| `ModalAnalysis` | `flexible/modal_analysis.py` | 模态分析 | 直接使用，用于太阳翼模态计算 |
| `SolarArray` | `flexible/solar_array.py` | 太阳能帆板 | 扩展，添加部署关节和铰链 |
| `Antenna` | `flexible/antenna.py` | 天线 | 直接使用，作为可选附件 |

#### 利用方案
```python
# 直接使用
from spacedyn.orbital import OrbitalDynamics, AttitudeDynamics, OrbitalElements
from spacedyn.flexible import FlexibleBody, ModalAnalysis, SolarArray

# 扩展 SolarArray
class DeployableSolarArray(SolarArray):
    """可展开的太阳翼"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 新增部署关节
        self.deployment_angle = 0.0  # 当前展开角度
        self.deployment_velocity = 0.0  # 展开速度
        self.is_locked = False  # 是否锁定
        
        # 部署铰链
        self.hinge_stiffness = 1000.0  # Nm/rad
        self.hinge_damping = 10.0  # Nm·s/rad
    
    def get_deployment_torque(self, target_angle, dt):
        """计算展开力矩"""
        # PD控制
        Kp = 50.0
        Kd = 5.0
        
        angle_error = target_angle - self.deployment_angle
        torque = Kp * angle_error - Kd * self.deployment_velocity
        
        # 添加柔性耦合
        modal_torque = self._compute_modal_coupling_torque()
        
        return torque + modal_torque
```

---

## 总体架构设计

### 系统分层架构

```
┌─────────────────────────────────────────────────────────────┐
│                   用户应用层                              │
│  (examples, scripts, analysis tools)                      │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                  高级仿真接口层                            │
│  ├─ OrbitalRobotSimulator (轨道-姿态-机械臂耦合)        │
│  ├─ MissionScenarios (任务场景)                           │
│  └─ VisualizationTools (可视化工具)                       │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                  核心仿真引擎层                            │
│  ├─ OrbitalDynamics (轨道)                               │
│  ├─ AttitudeDynamics (姿态)                              │
│  ├─ FlexibleDynamics (柔性)                               │
│  └─ MuJoCoSimulator (多体动力学)                          │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                  模型构建层                                │
│  ├─ SpaceRobotModel (空间机器人模型)                       │
│  ├─ SolarArrayBuilder (太阳翼构建)                         │
│  └─ ManipulatorBuilder (机械臂构建)                       │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                  数据模型层 (现有)                          │
│  ├─ ModelParameters, SpaceDynState                        │
│  ├─ LinkParameters, JointParameters                       │
│  └─ OrbitalElements, AttitudeState                        │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                  物理引擎层 (MuJoCo)                        │
│  └─ MjModel, MjData, mj_step                           │
└─────────────────────────────────────────────────────────────┘
```

---

## 核心模块设计

### 模块1: 空间机器人模型构建

#### 1.1 太阳翼配置类

**文件**: `spacedyn/models/solar_array_satellite.py`

```python
@dataclass
class SolarWingConfig:
    """太阳翼配置"""
    # 几何参数
    position: np.ndarray  # 安装位置 [m]
    axis: str  # "left" or "right"
    num_panels: int = 2  # 面板数量
    
    # 单板参数
    panel_length: float = 5.0  # 单板长度 [m]
    panel_width: float = 2.0  # 单板宽度 [m]
    panel_thickness: float = 0.02  # 单板厚度 [m]
    
    # 材料参数
    material_density: float = 2700.0  # 铝合金 [kg/m^3]
    elastic_modulus: float = 69e9  # 杨氏模量 [Pa]
    
    # 部署参数
    deployment_angle: float = 0.0  # 当前展开角度 [rad]
    max_deployment_angle: float = np.pi  # 最大展开角度 [rad]
    deployment_speed: float = 0.05  # 展开速度 [rad/s]
    
    # 柔性参数
    is_flexible: bool = True
    num_modes: int = 5  # 模态数量
    
    # 太阳能参数
    efficiency: float = 0.28  # 光电效率
    specular_reflectance: float = 0.1  # 镜面反射率
    diffuse_reflectance: float = 0.2  # 漫反射率
    
    def get_total_mass(self) -> float:
        """计算太阳翼总质量"""
        # 面板质量
        panel_mass = (self.panel_length * self.panel_width * 
                     self.panel_thickness * self.material_density)
        
        # 结构质量 (铰链、支架等)
        structure_mass = panel_mass * 0.2
        
        return self.num_panels * (panel_mass + structure_mass)
    
    def get_inertia_at_mount(self) -> np.ndarray:
        """计算在安装点的惯量张量"""
        mass = self.get_total_mass()
        
        # 简化为矩形板的惯量
        L = self.panel_length * self.num_panels
        W = self.panel_width
        
        Ix = mass * (W**2) / 12
        Iy = mass * (L**2) / 12
        Iz = mass * (L**2 + W**2) / 12
        
        return np.diag([Ix, Iy, Iz])
    
    def get_power_output(
        self,
        sun_vector: np.ndarray,
        attitude_matrix: np.ndarray,
        deployment_angle: float
    ) -> float:
        """计算发电功率"""
        # 太阳常数
        solar_constant = 1361.0  # W/m^2
        
        # 太阳方向在本体坐标系
        sun_body = attitude_matrix.T @ sun_vector
        
        # 面板法线 (考虑展开角度)
        normal = np.array([np.sin(deployment_angle), 0, np.cos(deployment_angle)])
        
        # 入射角余弦
        cos_angle = np.dot(sun_body, normal)
        
        if cos_angle < 0:
            return 0.0  # 太阳在背面
        
        # 有效面积 (考虑展开角度)
        effective_area = (self.panel_length * self.panel_width * 
                         self.num_panels * cos_angle)
        
        # 功率 = 太阳常数 × 面积 × 效率 × 入射角余弦
        power = solar_constant * effective_area * self.efficiency * cos_angle
        
        return power
```

#### 1.2 机械臂配置类

```python
@dataclass
class ManipulatorConfig:
    """机械臂配置"""
    # 自由度
    num_joints: int = 7
    
    # 连杆参数
    link_lengths: List[float] = field(default_factory=lambda: [0.5, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1])
    link_masses: List[float] = field(default_factory=lambda: [5.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.5])
    
    # 关节参数
    joint_types: List[str] = field(default_factory=lambda: ['R']*7)
    joint_axes: List[np.ndarray] = field(default_factory=lambda: [
        np.array([0, 1, 0]),   # 肩部俯仰
        np.array([1, 0, 0]),   # 肩部滚动
        np.array([0, 0, 1]),   # 肩部偏航
        np.array([1, 0, 0]),   # 肘部
        np.array([0, 1, 0]),   # 手腕俯仰
        np.array([1, 0, 0]),   # 手腕滚动
        np.array([0, 0, 1])    # 手腕偏航
    ])
    
    # 末端执行器
    gripper_type: str = "parallel"  # "parallel", "magnetic", "suction"
    gripper_force: float = 50.0  # N
    gripper_mass: float = 1.0  # kg
    
    def create_link_params(self) -> List[LinkParameters]:
        """创建连杆参数列表"""
        link_params = []
        for i in range(self.num_joints):
            # 简化惯量为对角阵
            inertia = np.diag([
                0.1 * self.link_masses[i],
                0.1 * self.link_masses[i],
                0.1 * self.link_masses[i]
            ])
            
            link_params.append(LinkParameters(
                mass=self.link_masses[i],
                inertia=inertia,
                center_of_mass=np.array([self.link_lengths[i]/2, 0, 0]),
                length=self.link_lengths[i],
                name=f"link_{i}"
            ))
        
        return link_params
    
    def create_joint_params(self) -> List[JointParameters]:
        """创建关节参数列表"""
        joint_params = []
        
        # 肩部位置 (在基座上)
        shoulder_pos = np.array([0.5, 0, 0.5])
        
        # 累积位置
        positions = [shoulder_pos]
        for i in range(1, self.num_joints):
            pos = positions[-1] + np.array([self.link_lengths[i-1], 0, 0])
            positions.append(pos)
        
        for i in range(self.num_joints):
            joint_params.append(JointParameters(
                joint_type=self.joint_types[i],
                axis=self.joint_axes[i],
                position=positions[i],
                limits=(-np.pi, np.pi),  # 简化限制
                name=f"joint_{i}"
            ))
        
        return joint_params
```

#### 1.3 带太阳翼的卫星模型

```python
class SolarArraySatellite:
    """带有可展开太阳翼的卫星/空间机器人"""
    
    def __init__(
        self,
        body_params: LinkParameters,
        left_wing: Optional[SolarWingConfig] = None,
        right_wing: Optional[SolarWingConfig] = None,
        manipulator: Optional[ManipulatorConfig] = None
    ):
        """
        初始化卫星模型
        
        Args:
            body_params: 卫星本体参数
            left_wing: 左翼配置 (None = 无左翼)
            right_wing: 右翼配置 (None = 无右翼)
            manipulator: 机械臂配置 (None = 无机械臂)
        """
        self.body_params = body_params
        self.left_wing = left_wing
        self.right_wing = right_wing
        self.manipulator = manipulator
        
        # 计算系统总参数
        self._compute_system_parameters()
    
    def _compute_system_parameters(self):
        """计算系统总质量和惯量"""
        # 基座质量
        total_mass = self.body_params.mass
        total_inertia = self.body_params.inertia.copy()
        
        # 添加太阳翼
        for wing in [self.left_wing, self.right_wing]:
            if wing is not None:
                wing_mass = wing.get_total_mass()
                total_mass += wing_mass
        
        # 添加机械臂
        if self.manipulator is not None:
            total_mass += sum(self.manipulator.link_masses)
            total_mass += self.manipulator.gripper_mass
        
        self.total_mass = total_mass
        self.total_inertia = total_inertia
    
    def to_model_parameters(self) -> ModelParameters:
        """转换为MuJoCo兼容的ModelParameters"""
        
        # 准备连杆列表
        link_params = []
        joint_params = []
        
        # 添加机械臂连杆
        if self.manipulator is not None:
            link_params.extend(self.manipulator.create_link_params())
            joint_params.extend(self.manipulator.create_joint_params())
        
        # 构建连通性
        if self.manipulator is None:
            num_links = 0
            connectivity = np.array([])
        else:
            num_links = self.manipulator.num_joints
            # 简化: 所有连杆串联
            connectivity = np.array([-1] + list(range(num_links-1)))
        
        return ModelParameters(
            num_links=num_links,
            link_params=link_params,
            joint_params=joint_params,
            connectivity=connectivity,
            end_effectors=[num_links-1] if num_links > 0 else [],
            base_params=self.body_params,
            solar_wings=[w for w in [self.left_wing, self.right_wing] if w is not None],
            manipulator_config=self.manipulator
        )
    
    def compute_power_generation(
        self,
        sun_vector: np.ndarray,
        attitude: np.ndarray,
        wing_angles: dict
    ) -> float:
        """
        计算总发电功率
        
        Args:
            sun_vector: 太阳方向 [ECI坐标系]
            attitude: 姿态四元数 [qw, qx, qy, qz]
            wing_angles: 太阳翼展开角度 {'left': angle, 'right': angle}
            
        Returns:
            总功率 [W]
        """
        # 转换四元数为旋转矩阵
        R = AttitudeDynamics.quaternion_to_rotation_matrix(attitude)
        
        total_power = 0.0
        
        # 左翼功率
        if self.left_wing is not None:
            left_angle = wing_angles.get('left', self.left_wing.deployment_angle)
            total_power += self.left_wing.get_power_output(
                sun_vector, R, left_angle
            )
        
        # 右翼功率
        if self.right_wing is not None:
            right_angle = wing_angles.get('right', self.right_wing.deployment_angle)
            total_power += self.right_wing.get_power_output(
                sun_vector, R, right_angle
            )
        
        return total_power
    
    def compute_center_of_mass(
        self,
        wing_angles: dict,
        arm_config: np.ndarray
    ) -> np.ndarray:
        """
        计算当前配置下的质心
        
        Args:
            wing_angles: 太阳翼展开角度
            arm_config: 机械臂关节角度
            
        Returns:
            质心位置 [m]
        """
        # 基座质心 (假设在原点)
        cm_body = self.body_params.center_of_mass
        mass_body = self.body_params.mass
        
        # 总质心
        total_cm = mass_body * cm_body
        total_mass = mass_body
        
        # 添加太阳翼贡献
        for wing, axis in [(self.left_wing, -1), (self.right_wing, 1)]:
            if wing is not None:
                angle = wing_angles.get(axis, wing.deployment_angle)
                # 简化: 翼中心在展开方向
                wing_pos = wing.position + np.array([
                    wing.panel_length * wing.num_panels * 0.5 * np.sin(angle),
                    0,
                    0
                ])
                wing_mass = wing.get_total_mass()
                total_cm += wing_mass * wing_pos
                total_mass += wing_mass
        
        return total_cm / total_mass
```

---

### 模块2: MuJoCo模型构建器

#### 2.1 太阳翼MuJoCo构建器

**文件**: `spacedyn/mujoco/solar_array_builder.py`

```python
class SolarArrayMuJoCoBuilder(MujocoModelBuilder):
    """扩展的MuJoCo构建器，支持太阳翼"""
    
    def _add_world(self):
        """添加世界和机器人"""
        super()._add_world()
        
        # 添加太阳翼
        if hasattr(self.model_params, 'solar_wings'):
            for wing in self.model_params.solar_wings:
                self._add_solar_wing(wing)
    
    def _add_solar_wing(self, wing_config: SolarWingConfig):
        """添加单个太阳翼"""
        wing_name = f"solar_wing_{wing_config.axis}"
        
        self.xml_parts.append(f'    <!-- Solar Wing ({wing_config.axis}) -->')
        self.xml_parts.append(f'    <body name="{wing_name}" pos="{wing_config.position[0]} {wing_config.position[1]} {wing_config.position[2]}">')
        
        # 部署关节 (连接到基座)
        axis_str = "0 1 0" if wing_config.axis == "left" else "0 -1 0"
        self.xml_parts.append(f'      <joint name="{wing_name}_deployment" type="hinge" axis="{axis_str}" limited="true" range="0 {wing_config.max_deployment_angle}" damping="0.1" />')
        
        # 部署驱动器
        self.xml_parts.append(f'      <actuator name="{wing_name}_deployment_act" gear="50" ctrllimited="true" ctrlrange="-50 50" joint="{wing_name}_deployment" />')
        
        # 面板几何体
        if wing_config.is_flexible:
            # 多体离散化方法
            self._add_flexible_solar_panels(wing_config, wing_name)
        else:
            # 刚体面板
            self._add_rigid_solar_panels(wing_config, wing_name)
        
        self.xml_parts.append('    </body>')
    
    def _add_flexible_solar_panels(
        self,
        wing_config: SolarWingConfig,
        wing_name: str
    ):
        """添加柔性太阳翼 (多体离散化)"""
        
        # 每块面板分为多个小段
        segments_per_panel = 5
        segment_length = wing_config.panel_length / segments_per_panel
        
        for panel_idx in range(wing_config.num_panels):
            for seg_idx in range(segments_per_panel):
                # 计算位置
                panel_offset = panel_idx * wing_config.panel_length
                seg_offset = seg_idx * segment_length
                total_offset = panel_offset + seg_offset
                
                # 位置 (相对于部署关节)
                x_pos = total_offset + segment_length / 2
                y_pos = 0
                z_pos = 0
                
                segment_name = f"{wing_name}_panel{panel_idx}_seg{seg_idx}"
                
                # 质量
                segment_mass = (wing_config.panel_length * wing_config.panel_width * 
                              wing_config.panel_thickness * wing_config.material_density /
                              segments_per_panel)
                
                # 几何体
                self.xml_parts.append(f'      <body name="{segment_name}" pos="{x_pos} {y_pos} {z_pos}">')
                self.xml_parts.append(f'        <geom name="{segment_name}_geom" type="box" size="{segment_length/2} {wing_config.panel_width/2} {wing_config.panel_thickness/2}" mass="{segment_mass}" material="solar_mat" />')
                
                # 柔性连接 (弹簧-阻尼器)
                if seg_idx > 0:
                    prev_name = f"{wing_name}_panel{panel_idx}_seg{seg_idx-1}"
                    self.xml_parts.append(f'        <joint name="{segment_name}_flex" type="hinge" axis="0 0 1" limited="true" range="-0.1 0.1" spring="10000" damping="100" />')
                elif panel_idx > 0:
                    prev_name = f"{wing_name}_panel{panel_idx-1}_seg{segments_per_panel-1}"
                    self.xml_parts.append(f'        <joint name="{segment_name}_flex" type="hinge" axis="0 0 1" limited="true" range="-0.1 0.1" spring="10000" damping="100" />')
                else:
                    # 第一段连接到部署关节 (已在父body添加)
                    pass
                
                self.xml_parts.append('      </body>')
    
    def _add_rigid_solar_panels(
        self,
        wing_config: SolarWingConfig,
        wing_name: str
    ):
        """添加刚性太阳翼"""
        
        total_length = wing_config.panel_length * wing_config.num_panels
        
        # 质量
        total_mass = wing_config.get_total_mass()
        
        # 几何体
        self.xml_parts.append(f'      <geom name="{wing_name}_geom" type="box" size="{total_length/2} {wing_config.panel_width/2} {wing_config.panel_thickness/2}" mass="{total_mass}" material="solar_mat" />')
    
    def _add_assets(self):
        """添加材质和纹理"""
        super()._add_assets()
        
        # 太阳能电池纹理
        self.xml_parts.append('    <texture name="solar_cell" type="2d" builtin="checker" width="64" height="64" rgb1="0.2 0.2 0.2" rgb2="0.1 0.1 0.1" />')
        self.xml_parts.append('    <material name="solar_mat" texture="solar_cell" texrepeat="20 8" rgba="0.2 0.3 0.8 1" />')
```

#### 2.2 扩展的仿真器

```python
class OrbitalRobotSimulator(MujocoSimulator):
    """轨道-姿态-机械臂耦合仿真器"""
    
    def __init__(
        self,
        model,
        data,
        orbit: OrbitalElements,
        satellite: SolarArraySatellite
    ):
        """
        初始化耦合仿真器
        
        Args:
            model: MuJoCo模型
            data: MuJoCo数据
            orbit: 轨道要素
            satellite: 卫星模型
        """
        super().__init__(model, data)
        
        self.orbit = orbit
        self.satellite = satellite
        
        # 动力学模块
        self.orbital_dynamics = OrbitalDynamics()
        self.attitude_dynamics = AttitudeDynamics()
        
        # 轨道状态 [rx, ry, rz, vx, vy, vz]
        self.orbital_state = orbit.to_state_vector(0)
        
        # 姿态状态
        self.attitude_state = AttitudeState(
            q=np.array([1.0, 0.0, 0.0, 0.0]),
            omega=np.zeros(3)
        )
        
        # 太阳翼状态
        self.wing_states = {
            'left': {'angle': 0.0, 'velocity': 0.0},
            'right': {'angle': 0.0, 'velocity': 0.0}
        }
        
        # 太阳方向 (简化: 固定在ECI坐标系)
        self.sun_vector = np.array([1.0, 0.0, 0.0])
        
        # 柔性体动力学
        self.flexible_bodies = []
        for wing in [satellite.left_wing, satellite.right_wing]:
            if wing is not None and wing.is_flexible:
                fb = FlexibleBody(...)
                self.flexible_bodies.append(fb)
    
    def step_coupled(self, dt: float, arm_control: np.ndarray = None):
        """
        步进耦合动力学
        
        Args:
            dt: 时间步长 [s]
            arm_control: 机械臂控制力矩
        """
        # 1. 更新轨道状态
        self.orbital_state = self.orbital_dynamics.propagate(
            self.orbital_state, dt, perturbations=['j2', 'drag']
        )
        
        # 2. 计算环境力矩
        r_body = self.orbital_state[:3]
        I_body = self.satellite.body_params.inertia
        
        # 重力梯度力矩
        gg_torque = self.attitude_dynamics.gravity_gradient_torque(r_body, I_body)
        
        # 太阳光压力矩
        srp_torque = self._compute_srp_torque()
        
        # 总外力矩
        external_torque = gg_torque + srp_torque
        
        # 3. 更新姿态动力学
        self.attitude_state = self.attitude_dynamics.propagate(
            self.attitude_state, dt, I_body, external_torque
        )
        
        # 4. 更新太阳翼柔性动力学
        self._update_solar_wing_dynamics(dt)
        
        # 5. 步进MuJoCo (机械臂)
        super().step(arm_control)
        
        # 6. 更新基座运动到MuJoCo
        self._sync_base_motion_to_mujoco()
        
        # 7. 计算并应用基座反作用力
        base_reaction = self._compute_base_reaction()
        self._apply_base_reaction(base_reaction)
    
    def _compute_srp_torque(self) -> np.ndarray:
        """计算太阳光压力矩"""
        # 简化: 仅考虑太阳翼的SRP
        torque = np.zeros(3)
        
        # 计算每个太阳翼的SRP力矩
        for wing in [self.satellite.left_wing, self.satellite.right_wing]:
            if wing is not None:
                # 计算力矩
                arm = wing.position
                force = self._compute_srp_force(wing)
                torque += np.cross(arm, force)
        
        return torque
    
    def _compute_srp_force(self, wing: SolarWingConfig) -> np.ndarray:
        """计算太阳翼SRP力"""
        # 太阳常数压力
        P0 = 4.56e-6  # N/m^2
        
        # 力 = 压力 × 面积 × (1 + 镜面反射 - 漫反射) × 入射角余弦
        # 简化计算
        area = wing.panel_length * wing.panel_width * wing.num_panels
        force_mag = P0 * area * (1 + wing.specular_reflectance - wing.diffuse_reflectance)
        
        # 力方向: 沿太阳方向
        return force_mag * self.sun_vector
    
    def _compute_base_reaction(self) -> np.ndarray:
        """计算机械臂对基座的反作用力矩"""
        # 从MuJoCo获取关节速度和加速度
        q = self.data.qpos
        dq = self.data.qvel
        
        # 计算雅可比
        J = self._compute_manipulator_jacobian(q)
        
        # 关节反作用力矩
        tau_reaction = J.T @ dq  # 简化
        
        return tau_reaction
    
    def _sync_base_motion_to_mujoco(self):
        """同步基座运动到MuJoCo"""
        # 设置基座位置和姿态
        self.data.qpos[0:3] = np.zeros(3)  # 局部坐标系
        self.data.qpos[3:7] = self.attitude_state.q
        
        # 设置基座速度
        self.data.qvel[0:3] = np.zeros(3)
        self.data.qvel[3:6] = self.attitude_state.omega
    
    def get_power_generation(self) -> float:
        """获取当前发电功率"""
        return self.satellite.compute_power_generation(
            self.sun_vector,
            self.attitude_state.q,
            {k: v['angle'] for k, v in self.wing_states.items()}
        )
    
    def get_full_state(self) -> dict:
        """获取完整状态"""
        return {
            'time': self.time,
            'orbital': {
                'position': self.orbital_state[:3],
                'velocity': self.orbital_state[3:],
                'altitude': np.linalg.norm(self.orbital_state[:3]) - OrbitalDynamics.R_EARTH
            },
            'attitude': {
                'quaternion': self.attitude_state.q,
                'angular_velocity': self.attitude_state.omega,
                'euler': self.attitude_dynamics.quaternion_to_euler(self.attitude_state.q)
            },
            'solar_wings': self.wing_states,
            'power': self.get_power_generation(),
            'robot': self.get_state()
        }
```

---

### 模块3: 任务场景库

#### 3.1 卫星部署场景

**文件**: `spacedyn/mujoco/mission_scenarios.py`

```python
class MissionScenarios:
    """空间机器人任务场景"""
    
    @staticmethod
    def solar_deployment_scenario():
        """
        场景: 太阳翼部署
        
        任务流程:
        1. 卫星入轨, 太阳翼折叠
        2. 初始姿态捕获
        3. 太阳翼展开 (左翼 -> 右翼)
        4. 展开后稳定
        5. 开始发电
        """
        scenario = {
            'name': 'solar_deployment',
            'duration': 300,  # 5分钟
            'phases': [
                {
                    'name': 'initialization',
                    'duration': 10,
                    'actions': ['detumble', 'attitude_capture']
                },
                {
                    'name': 'left_wing_deployment',
                    'duration': 60,
                    'actions': ['deploy_left_wing'],
                    'target_angle': np.pi,
                    'deployment_speed': 0.05
                },
                {
                    'name': 'stabilization',
                    'duration': 30,
                    'actions': ['suppress_vibration']
                },
                {
                    'name': 'right_wing_deployment',
                    'duration': 60,
                    'actions': ['deploy_right_wing'],
                    'target_angle': np.pi,
                    'deployment_speed': 0.05
                },
                {
                    'name': 'final_stabilization',
                    'duration': 140,
                    'actions': ['suppress_vibration', 'start_power']
                }
            ]
        }
        return scenario
    
    @staticmethod
    def grasping_scenario():
        """
        场景: 卫星抓取
        
        任务流程:
        1. 接近目标卫星
        2. 视觉识别和跟踪
        3. 接近和捕获
        4. 停靠和稳定
        5. 操作 (可选)
        """
        scenario = {
            'name': 'satellite_grasping',
            'duration': 600,  # 10分钟
            'phases': [
                {
                    'name': 'approach',
                    'duration': 200,
                    'actions': ['relative_navigation', 'visual_tracking'],
                    'target_distance': 10.0  # m
                },
                {
                    'name': 'capture_preparation',
                    'duration': 100,
                    'actions': ['align_grasper', 'arm_positioning'],
                    'target_position': np.array([0.5, 0, 0])
                },
                {
                    'name': 'grasping',
                    'duration': 50,
                    'actions': ['close_gripper', 'verify_grasp']
                },
                {
                    'name': 'berthing',
                    'duration': 150,
                    'actions': ['pull_to_body', 'lock_docking']
                },
                {
                    'name': 'stabilization',
                    'duration': 100,
                    'actions': ['attitude_sync', 'reaction_compensation']
                }
            ]
        }
        return scenario
    
    @staticmethod
    def debris_removal_scenario():
        """
        场景: 空间碎片清除
        
        特点:
        - 非合作目标 (翻滚)
        - 无姿态信息
        - 有限的燃料/电源
        """
        scenario = {
            'name': 'debris_removal',
            'duration': 900,  # 15分钟
            'phases': [
                {
                    'name': 'target_search',
                    'duration': 180,
                    'actions': ['radar_scan', 'optical_tracking']
                },
                {
                    'name': 'debris_characterization',
                    'duration': 120,
                    'actions': ['estimate_tumbling', 'estimate_mass']
                },
                {
                    'name': 'approach_and_capture',
                    'duration': 300,
                    'actions': ['tumble_matching', 'net_capture_or_grapple'],
                    'capture_method': 'adaptive'
                },
                {
                    'name': 'deorbit',
                    'duration': 300,
                    'actions': ['thrust_burn', 'drag_device_deployment']
                }
            ]
        }
        return scenario
```

---

### 模块4: 控制器

#### 4.1 太阳翼部署控制器

**文件**: `spacedyn/control/solar_deployment.py`

```python
class SolarDeploymentController:
    """太阳翼部署控制器"""
    
    def __init__(
        self,
        wing_configs: List[SolarWingConfig],
        deployment_speed: float = 0.05,
        max_torque: float = 50.0
    ):
        """
        初始化部署控制器
        
        Args:
            wing_configs: 太阳翼配置列表
            deployment_speed: 部署速度 [rad/s]
            max_torque: 最大力矩 [Nm]
        """
        self.wing_configs = wing_configs
        self.deployment_speed = deployment_speed
        self.max_torque = max_torque
        
        # 控制器
        self.position_ctrl = PDController(Kp=20.0, Kd=10.0)
        self.vibration_ctrl = PIDController(Kp=100.0, Kd=30.0, Ki=1.0)
        
        # 状态
        self.deployment_state = 'stowed'  # stowed, deploying, deployed
        self.start_time = None
        self.current_wings = 0  # 当前展开的太阳翼索引
    
    def start_deployment_sequence(self):
        """开始部署序列"""
        self.deployment_state = 'deploying'
        self.start_time = time.time()
        self.current_wings = 0
    
    def compute_deployment_torques(
        self,
        wing_angles: List[float],
        wing_velocities: List[float],
        wing_vibrations: List[np.ndarray],
        dt: float
    ) -> np.ndarray:
        """
        计算部署力矩
        
        Args:
            wing_angles: 太阳翼角度 [rad]
            wing_velocities: 太阳翼角速度 [rad/s]
            wing_vibrations: 太阳翼振动
            dt: 时间步长 [s]
            
        Returns:
            部署力矩 [Nm]
        """
        torques = []
        
        for i, config in enumerate(self.wing_configs):
            if self.deployment_state == 'deploying' and i == self.current_wings:
                # 当前正在展开的太阳翼
                target_angle = config.max_deployment_angle
                current_angle = wing_angles[i]
                
                # 位置控制
                pos_torque = self.position_ctrl.compute(
                    current_angle, target_angle, wing_velocities[i]
                )
                
                # 限制在最大力矩
                pos_torque = np.clip(pos_torque, -self.max_torque, self.max_torque)
                
                torques.append(pos_torque)
            else:
                # 锁定或未展开
                # 高刚度阻尼器实现锁定
                locking_torque = -1000.0 * wing_velocities[i]
                torques.append(locking_torque)
        
        return np.array(torques)
    
    def check_deployment_complete(
        self,
        wing_angles: List[float],
        wing_vibrations: List[np.ndarray]
    ) -> bool:
        """检查部署是否完成"""
        config = self.wing_configs[self.current_wings]
        angle_error = abs(config.max_deployment_angle - wing_angles[self.current_wings])
        
        # 角度接近目标
        angle_complete = angle_error < 0.01  # ~0.5°
        
        # 振动衰减
        vibration_complete = all(
            np.linalg.norm(vib) < 0.001
            for vib in wing_vibrations
        )
        
        return angle_complete and vibration_complete
    
    def advance_to_next_wing(self):
        """推进到下一个太阳翼"""
        self.current_wings += 1
        
        if self.current_wings >= len(self.wing_configs):
            self.deployment_state = 'deployed'
```

#### 4.2 反作用空间控制器

```python
class ReactionSpaceController:
    """反应空间控制 (最小化基座扰动)"""
    
    def __init__(
        self,
        manipulator: ManipulatorConfig,
        base_inertia: np.ndarray
    ):
        """
        初始化反应空间控制器
        
        Args:
            manipulator: 机械臂配置
            base_inertia: 基座惯量 [kg·m²]
        """
        self.manipulator = manipulator
        self.base_inertia = base_inertia
        
        # 任务空间控制器
        self.task_ctrl = PDController(Kp=50.0, Kd=20.0)
    
    def compute_joint_torques(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        x_target: np.ndarray,
        R_target: np.ndarray,
        J: np.ndarray,
        J_dot: np.ndarray
    ) -> np.ndarray:
        """
        计算关节力矩 (使用零空间控制)
        
        Args:
            q: 关节角度
            dq: 关节速度
            x_target: 目标位置
            R_target: 目标姿态矩阵
            J: 雅可比矩阵
            J_dot: 雅可比时间导数
            
        Returns:
            关节力矩 [Nm]
        """
        # 当前末端位姿
        x_current = J @ dq
        
        # 任务空间误差
        x_error = x_target - x_current
        
        # 任务空间力
        F_task = self.task_ctrl.compute(x_error, 0, x_current)
        
        # 关节力矩 (最小范数解)
        tau_task = J.T @ F_task
        
        # 零空间投影 (最小化基座反应)
        null_space = np.eye(len(q)) - J.T @ np.linalg.pinv(J.T)
        
        # 二级任务: 最小化关节速度
        q_null = -np.linalg.pinv(null_space) @ dq
        
        # 总力矩
        tau = tau_task + null_space @ q_null
        
        return tau
    
    def compute_base_reaction(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray
    ) -> np.ndarray:
        """计算基座反作用力矩"""
        # 简化模型
        # J = [J_base, J_arm]
        # tau_base = J_base.T @ (M * ddq + C * dq + g)
        
        # 返回基座力矩
        return np.zeros(3)  # 需要完整实现
```

---

### 模块5: 可视化工具

#### 5.1 太阳翼可视化

**文件**: `spacedyn/mujoco/solar_visualization.py`

```python
class SolarArrayVisualization:
    """太阳翼可视化工具"""
    
    @staticmethod
    def create_solar_cell_texture(cell_size: float = 0.1) -> str:
        """
        创建太阳能电池纹理
        
        Args:
            cell_size: 单个电池尺寸 [m]
            
        Returns:
            MuJoCo XML纹理定义
        """
        # 生成网格纹理
        xml = f'''
        <texture name="solar_cell" type="2d" builtin="checker" 
                width="64" height="64" rgb1="0.2 0.2 0.2" rgb2="0.1 0.1 0.1" />
        <material name="solar_mat" texture="solar_cell" 
                texrepeat="{10/cell_size} {10/cell_size}" 
                rgba="0.2 0.3 0.8 1" />
        '''
        return xml
    
    @staticmethod
    def plot_deployment_sequence(
        times: np.ndarray,
        wing_angles: np.ndarray,
        wing_vibrations: np.ndarray,
        power: np.ndarray
    ):
        """绘制部署序列"""
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        
        # 展开角度
        axes[0].plot(times, np.degrees(wing_angles))
        axes[0].set_ylabel('Deployment Angle [deg]')
        axes[0].set_title('Solar Wing Deployment')
        axes[0].grid(True)
        
        # 振动
        axes[1].plot(times, wing_vibrations)
        axes[1].set_ylabel('Vibration Amplitude [rad]')
        axes[1].grid(True)
        
        # 功率
        axes[2].plot(times, power)
        axes[2].set_ylabel('Power Generation [W]')
        axes[2].set_xlabel('Time [s]')
        axes[2].grid(True)
        
        plt.tight_layout()
        plt.savefig('solar_deployment.png', dpi=150)
        plt.close()
    
    @staticmethod
    def visualize_flexible_mode(
        mode_shape: np.ndarray,
        frequency: float
    ):
        """可视化柔性模态"""
        fig, ax = plt.subplots(figsize=(10, 4))
        
        x = np.linspace(0, len(mode_shape), 100)
        y = np.interp(x, np.arange(len(mode_shape)), mode_shape)
        
        ax.plot(x, y)
        ax.set_xlabel('Position along wing [m]')
        ax.set_ylabel('Displacement [m]')
        ax.set_title(f'Vibration Mode: {frequency:.2f} Hz')
        ax.grid(True)
        
        plt.tight_layout()
        plt.savefig('flexible_mode.png', dpi=150)
        plt.close()
```

---

## 实施计划

### Phase A: 核心模型构建 (1.5周)

#### Week 1: 太阳翼模型
- [ ] 创建 `SolarWingConfig` 类
- [ ] 创建 `DeployableSolarArray` 类
- [ ] 扩展 `SolarArray` 支持部署关节
- [ ] 实现 `SolarArraySatellite` 类

#### Week 1.5: 机械臂模型
- [ ] 创建 `ManipulatorConfig` 类
- [ ] 实现7-DOF机械臂模板
- [ ] 创建 `create_space_robot_with_solar_wings()` 函数
- [ ] 单元测试

**交付物**:
- `spacedyn/models/solar_array_satellite.py`
- `tests/test_solar_array_models.py`

---

### Phase B: MuJoCo集成 (1.5周)

#### Week 2.5: MuJoCo构建器
- [ ] 创建 `SolarArrayMuJoCoBuilder` 类
- [ ] 实现多体离散化柔性太阳翼
- [ ] 添加太阳翼纹理和材质
- [ ] 实现部署驱动器

#### Week 3: 耦合仿真器
- [ ] 创建 `OrbitalRobotSimulator` 类
- [ ] 实现轨道-姿态耦合
- [ ] 实现太阳翼柔性动力学
- [ ] 实现基座反作用计算

**交付物**:
- `spacedyn/mujoco/solar_array_builder.py`
- `spacedyn/mujoco/orbital_robot_sim.py`
- `tests/test_mujoco_integration.py`

---

### Phase C: 控制器实现 (1周)

#### Week 4: 部署和操作控制
- [ ] 实现 `SolarDeploymentController` 类
- [ ] 实现 `ReactionSpaceController` 类
- [ ] 实现振动抑制算法
- [ ] 实现太阳追踪控制

**交付物**:
- `spacedyn/control/solar_deployment.py`
- `spacedyn/control/reaction_space.py`
- `tests/test_controllers.py`

---

### Phase D: 任务场景 (1周)

#### Week 5: 场景库
- [ ] 实现 `MissionScenarios` 类
- [ ] 实现太阳翼部署场景
- [ ] 实现卫星抓取场景
- [ ] 实现碎片清除场景

**交付物**:
- `spacedyn/mujoco/mission_scenarios.py`

---

### Phase E: 可视化和示例 (1.5周)

#### Week 5.5: 可视化工具
- [ ] 创建 `SolarArrayVisualization` 类
- [ ] 实现部署动画
- [ ] 实现模态可视化
- [ ] 实现功率可视化

#### Week 6: 演示示例
- [ ] `examples/24_solar_deployment.py`
- [ ] `examples/25_solar_flexible_dynamics.py`
- [ ] `examples/26_solar_power_tracking.py`
- [ ] `examples/27_robot_with_solar_wings.py`
- [ ] `examples/28_complete_spacecraft.py`

**交付物**:
- `spacedyn/mujoco/solar_visualization.py`
- 5个完整示例

---

### Phase F: 文档和优化 (0.5周)

#### Week 6.5: 文档和优化
- [ ] 编写 `docs/SPACE_ROBOT_GUIDE.md`
- [ ] 更新 `docs/MUJOCO_INTEGRATION.md`
- [ ] 性能优化和内存检查
- [ ] 最终集成测试

**交付物**:
- 完整文档
- 测试报告

---

## 测试与验证

### 单元测试

```python
# tests/test_solar_array_models.py

def test_solar_wing_config():
    """测试太阳翼配置"""
    wing = SolarWingConfig(
        position=np.array([1.0, 0, 0]),
        axis="right",
        num_panels=2,
        panel_length=5.0,
        panel_width=2.0
    )
    
    assert wing.get_total_mass() > 0
    assert wing.get_inertia_at_mount().shape == (3, 3)

def test_power_computation():
    """测试功率计算"""
    wing = SolarWingConfig(
        position=np.array([1.0, 0, 0]),
        axis="right",
        num_panels=2
    )
    
    # 太阳正面
    sun_vec = np.array([1.0, 0, 0])
    attitude = np.array([1.0, 0, 0, 0])
    power = wing.get_power_output(sun_vec, np.eye(3), np.pi/2)
    
    assert power > 0

def test_satellite_model():
    """测试卫星模型"""
    body = LinkParameters(
        mass=100.0,
        inertia=np.diag([20, 20, 20]),
        center_of_mass=np.zeros(3),
        length=1.0
    )
    
    left_wing = SolarWingConfig(
        position=np.array([-1.0, 0, 0]),
        axis="left",
        num_panels=2
    )
    
    right_wing = SolarWingConfig(
        position=np.array([1.0, 0, 0]),
        axis="right",
        num_panels=2
    )
    
    sat = SolarArraySatellite(body, left_wing, right_wing)
    assert sat.total_mass > 100
```

### 集成测试

```python
# tests/test_integration.py

def test_deployment_simulation():
    """测试部署仿真"""
    # 创建模型
    sat = create_space_robot_with_solar_wings()
    model, data = create_mujoco_model_from_parameters(sat)
    
    # 创建仿真器
    orbit = OrbitalElements.from_keplerian(7000e3, 0.001)
    sim = OrbitalRobotSimulator(model, data, orbit, sat)
    
    # 运行部署
    controller = SolarDeploymentController(sat.solar_wings)
    for _ in range(1000):
        controller.start_deployment_sequence()
        sim.step_coupled(dt=0.01)
    
    # 验证
    assert sim.wing_states['left']['angle'] > 0

def test_power_generation():
    """测试发电"""
    sat = create_space_robot_with_solar_wings()
    
    # 太阳正面
    sun_vec = np.array([1.0, 0, 0])
    attitude = np.array([1.0, 0, 0, 0])
    angles = {'left': np.pi/2, 'right': np.pi/2}
    
    power = sat.compute_power_generation(sun_vec, attitude, angles)
    assert power > 1000  # kW级
```

---

## 技术挑战与解决方案

### 挑战1: 柔性体建模精度 vs 计算效率

**问题**:
- 细粒度柔性建模计算量大
- 粗粒度精度不够

**解决方案**:
```python
# 自适应多体离散化
class AdaptiveSolarWing:
    def __init__(self, config: SolarWingConfig):
        # 根据面板长度和模态频率自动确定分段数
        num_segments = self._compute_optimal_segments(config)
        self.segments = self._create_segments(config, num_segments)
    
    def _compute_optimal_segments(self, config):
        # 基于弯曲波波长的启发式方法
        first_mode_freq = 0.5  # Hz (典型值)
        wave_speed = 500  # m/s (铝)
        wavelength = wave_speed / first_mode_freq
        
        # 每个波长至少10段
        return max(int(config.panel_length * 10 / wavelength), 5)
```

---

### 挑战2: 基座反作用力矩计算

**问题**:
- 微重力下基座易受扰动
- 机械臂运动导致基座旋转

**解决方案**:
```python
# 反作用零空间控制
class ReactionSpaceController:
    def compute_null_space_control(self, J, M, q_dot):
        # 零空间投影
        J_pinv = np.linalg.pinv(J)
        N = np.eye(len(q_dot)) - J_pinv @ J
        
        # 最小化基座力矩
        tau_null = N @ (-q_dot)  # 阻尼关节速度
        
        return tau_null
```

---

### 挑战3: 部署过程中的振动

**问题**:
- 太阳翼展开时激发振动
- 振动影响部署精度和稳定性

**解决方案**:
```python
# 主动振动抑制
class VibrationSuppressor:
    def __init__(self, num_modes=5):
        # 模态控制
        self.modal_ctrl = [PIDController() for _ in range(num_modes)]
        
    def compute_suppression_torque(self, modal_states, target_modal_states):
        # 模态空间控制
        torques = []
        for i, (ctrl, state, target) in enumerate(zip(
            self.modal_ctrl, modal_states, target_modal_states
        )):
            tau = ctrl.compute(state, target, 0)
            torques.append(tau)
        
        return np.array(torques)
```

---

### 挑战4: 轨道-姿态-机械臂耦合

**问题**:
- 三个动力学系统相互耦合
- 数值稳定性

**解决方案**:
```python
# 分离时间尺度
class CoupledIntegrator:
    def step(self, dt):
        # 轨道 (大时间步长)
        dt_orbit = dt
        self.orbit_state = self.orbital_dynamics.propagate(
            self.orbit_state, dt_orbit
        )
        
        # 姿态 (中等时间步长)
        dt_attitude = dt / 10
        for _ in range(10):
            self.attitude_state = self.attitude_dynamics.propagate(
                self.attitude_state, dt_attitude
            )
        
        # 机械臂 (小时间步长)
        dt_arm = dt / 100
        for _ in range(100):
            self.mujoco_sim.step(dt_arm)
```

---

### 挑战5: 实时可视化性能

**问题**:
- 复杂3D模型渲染慢
- 传感器数据更新频率高

**解决方案**:
```python
# 多线程渲染
class AsyncRenderer:
    def __init__(self, model, data):
        self.render_thread = threading.Thread(target=self._render_loop)
        self.data_queue = queue.Queue()
    
    def _render_loop(self):
        while True:
            state = self.data_queue.get()
            self._render_frame(state)
    
    def add_frame(self, state):
        self.data_queue.put(state)
```

---

## 文件结构总结

### 新增文件

```
spacedyn/
├── models/
│   └── solar_array_satellite.py      [新增] 太阳翼卫星模型
├── mujoco/
│   ├── solar_array_builder.py          [新增] MuJoCo构建器
│   ├── orbital_robot_sim.py          [新增] 耦合仿真器
│   ├── mission_scenarios.py          [新增] 任务场景
│   └── solar_visualization.py       [新增] 可视化工具
├── control/
│   ├── solar_deployment.py          [新增] 部署控制
│   └── reaction_space.py            [新增] 反作用空间控制
└── __init__.py                      [更新] 导出新增类

examples/
├── 24_solar_deployment.py          [新增] 部署演示
├── 25_solar_flexible_dynamics.py  [新增] 柔性动力学
├── 26_solar_power_tracking.py      [新增] 功率跟踪
├── 27_robot_with_solar_wings.py    [新增] 机械臂+太阳翼
└── 28_complete_spacecraft.py      [新增] 完整仿真

tests/
├── test_solar_array_models.py       [新增] 模型测试
├── test_mujoco_integration.py      [新增] MuJoCo集成测试
└── test_integration.py             [新增] 集成测试

docs/
├── SPACE_ROBOT_GUIDE.md          [新增] 空间机器人指南
├── SOLAR_ARRAY_DESIGN.md         [新增] 太阳翼设计文档
└── MUJOCO_INTEGRATION.md        [更新] 添加新章节
```

### 修改的现有文件

| 文件 | 修改内容 |
|------|---------|
| `spacedyn/models/__init__.py` | 添加 `SolarWingConfig`, `ManipulatorConfig`, `SolarArraySatellite` 导出 |
| `spacedyn/models/parameters.py` | 扩展 `ModelParameters` 添加 `solar_wings` 和 `manipulator_config` 字段 |
| `spacedyn/mujoco/__init__.py` | 添加 `SolarArrayMuJoCoBuilder`, `OrbitalRobotSimulator` 导出 |
| `spacedyn/__init__.py` | 添加新模块导出 |

---

## 预计工作量汇总

| 阶段 | 任务 | 代码行数 | 时间 |
|------|------|---------|------|
| Phase A | 核心模型构建 | ~1500行 | 1.5周 |
| Phase B | MuJoCo集成 | ~1500行 | 1.5周 |
| Phase C | 控制器实现 | ~1000行 | 1周 |
| Phase D | 任务场景 | ~800行 | 1周 |
| Phase E | 可视化和示例 | ~2500行 | 1.5周 |
| Phase F | 文档和优化 | ~500行 | 0.5周 |
| **总计** | | **~7800行** | **7周** |

---

## 里程碑

| 里程碑 | 日期 | 交付物 |
|--------|------|--------|
| M1: 太阳翼模型完成 | Week 1 | SolarWingConfig, DeployableSolarArray |
| M2: 机械臂模型完成 | Week 1.5 | ManipulatorConfig, 7-DOF robot |
| M3: MuJoCo集成完成 | Week 3 | SolarArrayMuJoCoBuilder, OrbitalRobotSimulator |
| M4: 控制器完成 | Week 4 | DeploymentController, ReactionSpaceController |
| M5: 任务场景完成 | Week 5 | MissionScenarios (部署、抓取、碎片) |
| M6: 示例完成 | Week 6.5 | 5个完整演示示例 |
| M7: 项目完成 | Week 7 | 完整系统、文档、测试 |

---

## 风险和缓解措施

| 风险 | 影响 | 概率 | 缓解措施 |
|------|------|------|---------|
| 柔性体建模不稳定 | 高 | 中 | 使用保守时间步长, 增加阻尼 |
| MuJoCo性能不足 | 中 | 中 | 简化模型, 多线程渲染 |
| 轨道-姿态耦合数值误差 | 高 | 低 | 使用高精度积分器, 验证能量守恒 |
| 测试覆盖不足 | 中 | 低 | 增加单元测试和集成测试 |
| 文档不完整 | 低 | 低 | 并行编写文档 |

---

## 总结

本路线图详细规划了基于现有PySpaceDyn项目构建空间机器人仿真系统的完整方案:

1. **充分利用现有成果**: Phase 1-4的所有模块都被直接利用或小幅扩展
2. **模块化设计**: 每个模块独立实现和测试
3. **渐进式实施**: 6个阶段, 7周完成
4. **详细技术方案**: 每个模块都有详细的设计和代码框架
5. **完整的测试和文档**: 单元测试、集成测试、用户指南

**核心创新点**:
- 太阳翼柔性建模 (多体离散化)
- 轨道-姿态-机械臂三重耦合
- 反作用空间控制 (最小化基座扰动)
- 任务场景库 (部署、抓取、碎片清除)
- 完整的仿真和可视化系统

项目完成后, 将提供:
- ✅ 带有1-2个大型太阳翼的空间机器人模型
- ✅ 完整的MuJoCo仿真集成
- ✅ 多个任务场景演示
- ✅ 3D实时可视化
- ✅ 完整的文档和测试
