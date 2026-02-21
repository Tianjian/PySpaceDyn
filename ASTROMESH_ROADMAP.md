# AstroMesh 反射天线开发路线图（基于实际实现进度 v6.4）

## 项目概述

通过**2 DOF 关节连接到反射天线某个rib末端**，控制 AstroMesh 反射天线（**0.9m 半径正圆抛物面**），采用**雨伞式折叠结构**，实现可展开天线的建模、仿真和可视化。

**设计理念**：
- **雨伞式桁架**：6个多节铰链连杆从Hub辐射展开
- **锁止机制**：连杆展开后通过关节范围限制和静态保持实现锁止
- **弹性反射面**：仅视觉绘制，不参与物理仿真，展开后根据锚点位置拟合曲面
- **正圆抛物面**：使用圆形网格生成器，沿径向和角度方向均匀分布顶点
- **Rib末端关节**：2 DOF关节连接到某个rib末端，控制反射面指向（Y轴和Z轴旋转）

---

## 技术规格（已验证）

### AstroMesh 天线参数
| 参数 | 实际值 |
|------|--------|
| 反射面形状 | **正圆抛物面**（非椭圆）|
| 反射面半径 | 0.9 m |
| 反射面中心 | (0, 0, -0.18) m |
| 抛物面曲率 | -0.3 |
| 连杆数量 | 6 个雨伞式连杆 |
| 每个连杆段数 | 3 段铰链结构（link1, link2, link3）|
| 连杆长度 | 0.3m × 3 = 0.9m（单连杆总长）|
| 连杆半径 | 1.5cm (0.015m) |
| 连杆质量 | 0.05kg/每段 (测试脚本) 或 0.1kg/每段 (默认配置) |
| Hub 半径 | 6cm (0.06m - 测试脚本) 或 5cm (默认配置) |

### Rib末端关节配置（待实现）
| 关节 | 旋转轴 | 角度范围 | 功能 |
|------|--------|----------|------|
| Joint Y | Y轴 (Pitch) | [-90°, +90°] | 绕Y轴旋转（俯仰）|
| Joint Z | Z轴 (Yaw) | [-180°, 180°] | 绕Z轴旋转（偏航）|

**设计方案**：
- 关节连接到某个rib末端（如rib_0）
- 通过2 DOF控制整个AstroMesh的指向
- 关节作为机械臂末端连接点

### 关节配置（从配置文件读取）
| 关节 | 旋转轴 | qpos 范围 | ref 值 | 实际旋转角 | 功能 |
|------|--------|-----------|--------|------------|------|
| Hinge1 | -Y轴 | (1.3, 3.0) | 1.5 | (-0.2, 1.5) rad ≈ (-11°, 86°) | Hub→Link1 |
| Hinge2 | +Y轴 | (3.6, 6.5) | 1.5 | (2.1, 5.0) rad ≈ (120°, 286°) | Link1→Link2 |
| Hinge3 | -Y轴 | (3.2, 6.5) | 1.5 | (1.5, 5.0) rad ≈ (86°, 286°) | Link2→Link3 |
| Hub固定 | N/A | N/A | N/A | N/A | 固定在原点 |

**关键公式**：
```python
# MuJoCo 旋转角度计算
actual_rotation = qpos - ref

# 示例（Hinge1）:
# qpos=1.3, ref=1.5: rotation = -0.2 rad ≈ -11° (向上，展开状态)
# qpos=3.0, ref=1.5: rotation = 1.5 rad ≈ 86° (接近水平)
```

**展开过程**：
- Stowed (收拢): qpos = max (1.3, 3.6, 3.0) → 关节向下折叠
- Deployed (展开): qpos = min (3.0, 6.5, 6.5) → 关节接近水平
- 动画插值: 从 max 线性插值到 min

### 反射面配置（从配置文件读取）
| 参数 | 实际值 | 说明 |
|------|--------|------|
| 反射面类型 | 正圆抛物面 | 非椭圆，使用圆形网格 |
| reflector_center_z | -0.18 m | 反射面圆心Z坐标 |
| reflector_radius | 0.9 m | 反射面半径（圆形）|
| reflector_curvature | -0.3 | 抛物面曲率参数 |
| reflector_adjusted_center_z | -0.03 m | Z中心经验调整值 |
| reflector_radial_segments | 20 | 径向分段数 |
| reflector_angular_segments | 30 | 角度分段数 |
| mesh_rgba | (1.0, 0.84, 0.0, 0.3) | 金色，30%透明度 |

**网格生成**：
- 使用圆形极坐标网格：从中心(0,0)到radius均匀分布
- 径向方向：20段，从0到0.9m
- 角度方向：30段，0到2π（360°）
- 顶点计算：`x = r*cos(θ), y = r*sin(θ), z = curvature*(r/radius)² + adjusted_center_z`

**双面渲染**：
- 网格生成时为每个三角形添加反向副本
- 确保反射面从两面都可见

### 末端 3 DOF 关节（未实现）
| 关节 | 旋转轴 | 角度范围 | 状态 |
|------|--------|----------|------|
| Joint 1 | X轴 (Roll) | [-180°, 180°] | ❌ 未实现 |
| Joint 2 | Y轴 (Pitch) | [-90°, +90°] | ❌ 未实现 |
| Joint 3 | Z轴 (Yaw) | [-180°, 180°] | ❌ 未实现 |

---

## 开发阶段划分

### Phase 1: 雨伞式桁架核心结构 ✅ 100% 完成

**目标**: 实现基本的雨伞式连杆结构和展开机制

| 子任务 | 状态 | 说明 |
|--------|------|------|
| 1.1 配置类设计 | ✅ 完成 | `UmbrellaRibConfig` 和 `AstroMeshConfig` |
| 1.2 运动学模型 | ✅ 完成 | `UmbrellaRib` 类，支持锚点位置计算 |
| 1.3 MuJoCo 构建 | ✅ 完成 | `UmbrellaAstroMeshBuilder._add_umbrella_rib()` |
| 1.4 参数配置化 | ✅ 完成 | 示例脚本使用配置参数 |
| 1.5 基础展开测试 | ✅ 完成 | 验证连杆可正常展开 |
| 1.6 完整示例脚本 | ✅ 完成 | `examples/30_astromesh_demo.py` |
| 1.7 参数完全可配置 | ✅ 完成 | 所有硬编码参数移至配置文件 |

**交付物**:
- `spacedyn/models/umbrella_rib.py`
- `spacedyn/models/astromesh_config.py` (包含所有可配置参数)
- `spacedyn/mujoco/umbrella_builder.py` (使用配置文件参数)
- `examples/30_astromesh_demo.py` (参数化完整示例)

---

### Phase 2: 物理与碰撞 ✅ 100% 完成

**目标**: 完善物理仿真和碰撞处理

| 子任务 | 状态 | 说明 |
|--------|------|------|
| 2.1 碰撞过滤实现 | ✅ 完成 | 135 个碰撞排除标签（6 ribs × 9 link pairs） |
| 2.2 展开动画优化 | ✅ 完成 | 三阶段动画（静态+展开+保持） |
| 2.3 关节参数调优 | ✅ 完成 | stiffness=10.0, damping=20.0 |
| 2.4 参数完全可配置 | ✅ 完成 | 关节参数从配置文件读取 |

**碰撞过滤详情**：
- 排除不同 rib 之间的连杆碰撞
- 保留同 rib 内的连杆碰撞
- 对于 6 个 ribs，生成 C(6,2) × 3 × 3 = 135 个 exclude 标签

**交付物**:
- ✅ 碰撞过滤 XML 生成（已启用）
- ✅ 完整的展开动画演示
- ✅ 所有关节参数可通过配置调整

---

### Phase 3: 反射面系统 ✅ 100% 完成

**目标**: 实现弹性反射面的可视化和拟合

| 子任务 | 状态 | 说明 |
|--------|------|------|
| 3.1 抛物面拟合算法 | ✅ 完成 | `EllipticalParaboloidFitter` 类（支持椭圆和圆）|
| 3.2 圆形网格生成器 | ✅ 完成 | `ReflectorMeshGenerator` 类，生成圆形极坐标网格 |
| 3.3 MuJoCo Mesh 生成 | ✅ 完成 | 自动生成 mesh asset 并集成到模型 |
| 3.4 半透明材质渲染 | ✅ 完成 | 可配置 RGBA 半透明颜色 |
| 3.5 双面渲染 | ✅ 完成 | 每个三角形添加反向副本 |
| 3.6 参数完全可配置 | ✅ 完成 | 反射面所有参数从配置文件读取 |

**反射面系统详情**：
- 从锚点位置拟合抛物面（使用椭圆抛物面拟合器，但实际使用圆形参数）
- **圆形极坐标网格**：从中心(0,0)到radius均匀分布，20径向×30角向分段
- 顶点计算：`z = curvature * (r/radius)² + adjusted_center_z`
- 双面渲染：每个三角形添加反向副本
- 集成到 `UmbrellaAstroMeshBuilder`，自动创建
- 半透明渲染（默认 opacity=0.3，金色）

**交付物**:
- ✅ `spacedyn/utils/reflector_mesh.py`
- ✅ `examples/31_astromesh_reflector.py`（完整演示）
- ✅ 双面渲染支持

---

### Phase 4: Rib末端 2 DOF 关节 ✅ 100% 完成

**目标**: 在某个rib末端添加2 DOF关节（Y轴和Z轴旋转）

| 子任务 | 状态 | 说明 |
|--------|------|------|
| 4.1 关节建模 | ✅ 完成 | 在rib_0末端添加2 DOF关节 |
| 4.2 关节范围设置 | ✅ 完成 | Y轴: [-90°, +90°], Z轴: [-180°, 180°] |
| 4.3 关节参数配置化 | ✅ 完成 | 从配置文件读取关节参数 |
| 4.4 位置控制接口 | ✅ 完成 | 关节角度控制 |
| 4.5 集成到Builder | ✅ 完成 | 修改UmbrellaAstroMeshBuilder |

**设计方案**:
- 关节位置：连接到rib_0末端（anchor点之后）
- 关节结构：
  1. Joint Y（Pitch）：绕世界Y轴旋转，俯仰控制
  2. Joint Z（Yaw）：绕世界Z轴旋转，偏航控制
- 关节顺序：Joint Y → Joint Z → AstroMesh Hub
- 控制方式：位置控制（positional actuator）

**参数配置**:
```python
# AstroMeshConfig 新增参数
rib_joint_y_range: Tuple[float, float] = (-np.pi/2, np.pi/2)  # [-90°, +90°]
rib_joint_z_range: Tuple[float, float] = (-np.pi, np.pi)        # [-180°, 180°]
rib_joint_stiffness: float = 10.0
rib_joint_damping: float = 20.0
rib_joint_enabled: bool = False  # Enable rib-end joints (set True to use)
```

**交付物**:
- ✅ 2 DOF 关节模型
- ✅ 关节控制演示脚本
- ✅ 配置参数集成

---

### Phase 5: 集成与演示 ⚠️ 60% 完成

**目标**: 完整的系统集成和用户演示

| 子任务 | 状态 | 说明 |
|--------|------|------|
| 5.1 独立 AstroMesh 演示 | ✅ 完成 | `examples/30_astromesh_demo.py` |
| 5.2 反射面演示 | ✅ 完成 | `examples/31_astromesh_reflector.py` |
| 5.3 Rib关节集成 | ❌ 未开始 | 2 DOF 关节实现后进行 |
| 5.4 完整任务演示 | ❌ 未开始 | 集成29/30/31号演示 |

**交付物**:
- 完整的集成测试脚本
- 用户使用文档

---

### Phase 6: 完整系统集成演示 🚧 0% 完成

**目标**: 创建统一的MuJoCo模型构建器，集成太空机器人和AstroMesh

**进展**:
- [x] 创建IntegratedSystemConfig配置类
- [x] 创建IntegratedAstroMeshSystemBuilder类
- [x] 实现基础XML结构
- [x] 实现space robot部分（base + solar wings + manipulator）
- [x] 实现2 DOF连接器（connector_2dof_Y + connector_2dof_Z）
- [x] 实现AstroMesh Hub
- [x] 实现雨伞式ribs（6个ribs，每ribs 3段铰链）
- [x] 实现反射面mesh生成
- [x] 测试模型构建成功
- [ ] 更新32号演示使用新构建器
- [ ] 添加collision filtering支持

**实现文件**:
- `spacedyn/models/integrated_system_config.py` - 统一系统配置类
- `spacedyn/mujoco/integrated_system_builder.py` - 集成系统构建器
- `test_integrated_builder.py` - 测试脚本
   - 展开卫星太阳翼（远端优先策略）
   - 显示太阳翼部署动画

3. **阶段3：机械臂部署**（30-50秒）
   - 展开机械臂
   - 机械臂运动到指定位置

4. **阶段4：AstroMesh展开**（50-75秒）
   - 展开rib结构（6个连杆）
   - 显示展开动画（静态+展开+保持）

5. **阶段5：反射面显示**（75-85秒）
   - 显示金色半透明反射面
   - 双面渲染效果

6. **阶段6：关节控制**（85-105秒）
   - Rib末端2 DOF关节控制
   - 调整反射面指向（俯仰和偏航）

**演示特点**:
- 多阶段动画过渡
- 坐标系可视化
- 实时状态显示
- 可暂停/继续控制
- 循环播放功能

**技术要点**:
- 集成三个独立的模型（太阳翼、机械臂、AstroMesh）
- 统一时间轴管理
- 关节状态协调
- 碰撞处理

| 子任务 | 状态 | 说明 |
|--------|------|------|
| 6.1 模型集成框架 | ❌ 未开始 | 创建统一模型构建器 |
| 6.2 太阳翼展开集成 | ❌ 未开始 | 集成29号演示代码 |
| 6.3 机械臂部署集成 | ❌ 未开始 | 集成29号演示代码 |
| 6.4 AstroMesh展开集成 | ❌ 未开始 | 集成30/31号演示代码 |
| 6.5 关节控制集成 | ❌ 未开始 | 集成Phase 4的2 DOF关节 |
| 6.6 动画时间轴管理 | ❌ 未开始 | 统一多阶段动画 |
| 6.7 演示脚本创建 | ❌ 未开始 | `examples/32_full_system_demo.py` |

**交付物**:
- `examples/32_full_system_demo.py`（完整系统演示脚本）
- 集成测试报告
- 用户使用文档

---

### Phase 7: 文档与测试 ✅ 90% 完成

**目标**: 完善文档和测试覆盖

| 子任务 | 状态 | 说明 |
|--------|------|------|
| 7.1 API 文档 | ✅ 完成 | 更新以反映最新实现 |
| 7.2 使用示例 | ⚠️ 待完善 | 添加32号完整演示文档 |
| 7.3 单元测试 | ⚠️ 待完善 | 提高代码覆盖率 |
| 7.4 视频演示 | ❌ 未开始 | 展示完整功能 |

**交付物**:
- ✅ 完整的 API 文档（本文档）
- ✅ 测试脚本验证配置参数
- 完整系统演示文档

---

## 核心实现分析

### 1. UmbrellaRib 模型类 (`spacedyn/models/umbrella_rib.py`)

**文件路径**: 完整实现（约 166 行）

**核心功能**:
```python
class UmbrellaRib:
    """伞式连杆模型，支持运动学计算"""

    def __init__(self, config: UmbrellaRibConfig, index: int):
        """初始化连杆，设置收拢状态（max angle）"""
        self.hinge1_angle = config.hinge1_angle_range[1]  # Max = stowed
        self.hinge2_angle = config.hinge2_angle_range[1]
        self.hinge3_angle = config.hinge3_angle_range[1]

    def get_hinge_angles(self) -> Tuple[float, float, float]:
        """获取当前关节角度"""

    def set_hinge_angles(self, angle1, angle2, angle3):
        """设置关节角度（带范围限制）"""

    def get_deployment_ratio(self) -> float:
        """获取展开比例 (0 = stowed, 1 = fully deployed)"""

    def is_fully_deployed(self, tolerance=0.01) -> bool:
        """检查是否完全展开"""

    def is_fully_stowed(self, tolerance=0.01) -> bool:
        """检查是否完全收拢"""

    def get_anchor_position(self, angle_offset: float) -> Tuple[float, float, float]:
        """计算锚点世界坐标（简化模型：3段连杆视为单直线）"""

    def get_total_length(self) -> float:
        """获取连杆总长度"""
```

**关键点**:
- 简化模型：将 3 段连杆视为单直线计算锚点位置（适用于展开状态）
- 角度范围：`hinge*_angle_range` 参数用于 UmbrellaRib 类
- 注意：`UmbrellaRibConfig` 中的 `hinge*_angle_range` 参数已废弃（DEPRECATED）
- 实际关节范围由 `AstroMeshConfig.hinge*_range` 控制

---

### 2. UmbrellaAstroMeshBuilder 类 (`spacedyn/mujoco/umbrella_builder.py`)

**文件路径**: 完整实现（约 535 行）

**核心方法**:

#### `build()` (第 34-49 行)
```python
def build(self) -> mujoco.MjModel:
    """构建 MuJoCo 模型"""
    xml_str = self._build_xml()
    model = mujoco.MjModel.from_xml_string(xml_str)
    # 设置初始状态为收拢（max angle）
    model.qpos0[:] = model.jnt_range[:, 1]
    return model
```

#### `_add_umbrella_rib()` (第 169-373 行)

**从配置文件读取的参数**:
```python
# 铰链范围 - 从配置文件读取
hinge1_range = self.config.hinge1_range  # (1.3, 3.0)
hinge2_range = self.config.hinge2_range  # (3.6, 6.5)
hinge3_range = self.config.hinge3_range  # (3.2, 6.5)

# ref 值（统一）- 从配置文件读取
hinge1_ref = self.config.hinge_ref  # 1.5
hinge2_ref = self.config.hinge_ref  # 1.5
hinge3_ref = self.config.hinge_ref  # 1.5

# 关节属性 - 从配置文件读取
stiffness = self.config.hinge_stiffness  # 10.0
damping = self.config.hinge_damping  # 20.0
```

**链杆方向**（四元数旋转）:
- Link1: 绕 Z 轴旋转 `angle_offset`（径向），再绕 Y 轴旋转 -90°（X 轴向上）
- Link2: 绕 Y 轴旋转 180°（X 轴向下）
- Link3: 绕 Y 轴旋转 180°（X 轴向上）

**关节轴方向**:
- Hinge1: axis="0 -1 0" (Y 轴负方向)
- Hinge2: axis="0 1 0" (Y 轴正方向)
- Hinge3: axis="0 -1 0" (Y 轴负方向)

#### `_add_collision_filtering()` (第 86-99 行)

**状态**: ✅ 方法存在，已在 `_build_xml()` 中调用

**功能**: 排除不同 rib 之间的连杆碰撞

---

### 3. `_add_reflector_mesh_asset()` (第 417-526 行)

**从配置文件读取的参数**:
```python
# 反射面参数（圆形正圆抛物面）- 从配置文件读取
reflector_center = np.array([0.0, 0.0, self.config.reflector_center_z])  # (-0.18)
reflector_radius = self.config.reflector_radius  # 0.9 (圆形半径，非椭圆)
curvature = self.config.reflector_curvature  # -0.3
adjusted_center_z = self.config.reflector_adjusted_center_z  # -0.03
radial_segments = self.config.reflector_radial_segments  # 20
angular_segments = self.config.reflector_angular_segments  # 30
```

**圆形极坐标网格生成**:
```python
# 生成圆形极坐标网格（ReflectorMeshGenerator.generate）
radii = np.linspace(0, max_radius, radial_segments)  # 0 到 0.9m
angles = np.linspace(0, 2*np.pi, angular_segments, endpoint=False)  # 0 到 360°

# 顶点计算
for r in radii:
    for theta in angles:
        x = r * cos(theta)
        y = r * sin(theta)
        z = curvature * (r / radius)**2 + adjusted_center_z
```

# 网格生成参数 - 从配置文件读取
generator = ReflectorMeshGenerator(
    radial_segments=self.config.reflector_radial_segments,  # 20
    angular_segments=self.config.reflector_angular_segments  # 30
)
```

**Anchor 参数**:
```python
# 从配置文件读取
anchor_radius = self.config.anchor_radius  # 0.02
anchor_mass = self.config.anchor_mass  # 0.01
```

---

### 4. ReflectorMeshGenerator 类 (`spacedyn/utils/reflector_mesh.py`)

**文件路径**: 完整实现（约 320 行）

**核心功能**:
- 抛物面拟合算法（支持椭圆和圆，实际使用圆形参数）
- **圆形极坐标网格生成**（非椭圆网格）
- 双面渲染支持（每个三角形添加反向副本）

**双面渲染实现**:
```python
# 生成双面三角形
for i in range(self.radial_segments - 1):
    for j in range(self.angular_segments):
        # 正面三角形
        faces.append([v0, v2, v1])
        faces.append([v1, v2, v3])

        # 背面三角形（反向缠绕顺序）
        faces.append([v1, v2, v0])
        faces.append([v3, v2, v1])
```

---

## 关键参数实际值

### 工作配置（当前默认配置）

| 参数 | 值 | 来源 | 说明 |
|------|-----|------|------|
| 反射面形状 | **正圆抛物面** | 实现 | 非椭圆 |
| link1_length | 0.30 m | UmbrellaRibConfig | |
| link2_length | 0.30 m | UmbrellaRibConfig | |
| link3_length | 0.30 m | UmbrellaRibConfig | |
| link_radius | 0.015 m (1.5cm) | UmbrellaRibConfig | |
| link_mass | 0.05 kg | 测试脚本（默认 0.1 kg）| |
| hub_radius | 0.06 m (6cm) | 测试脚本（默认 5 cm）| |
| hub_mass | 0.2 kg | AstroMeshConfig | |
| hinge1_range | (1.3, 3.0) | ✅ AstroMeshConfig | |
| hinge2_range | (3.6, 6.5) | ✅ AstroMeshConfig | |
| hinge3_range | (3.2, 6.5) | ✅ AstroMeshConfig | |
| hinge_ref | 1.5 | ✅ AstroMeshConfig | |
| joint stiffness | 10.0 | ✅ AstroMeshConfig | |
| joint damping | 20.0 | ✅ AstroMeshConfig | |
| reflector_center_z | -0.18 m | ✅ AstroMeshConfig | |
| reflector_radius | 0.9 m | ✅ AstroMeshConfig | **圆形半径** |
| reflector_curvature | -0.3 | ✅ AstroMeshConfig | |
| reflector_radial_segments | 20 | ✅ AstroMeshConfig | 径向分段 |
| reflector_angular_segments | 30 | ✅ AstroMeshConfig | 角度分段 |
| anchor_radius | 0.02 m | ✅ AstroMeshConfig | |
| anchor_mass | 0.01 kg | ✅ AstroMeshConfig | |
| mesh_rgba | (1.0, 0.84, 0.0, 0.3) | ✅ AstroMeshConfig | 金色 |

### 展开结果

- 6 个 rib 末端形成**完美圆形**
- 圆直径：**20.37 cm**
- 验证脚本：`calculate_deployed_circle.py`
- 展开动画流畅，无碰撞问题

---

## 已验证功能

### ✅ 连杆展开
- 6 个 rib 可以正常展开
- 关节旋转方向正确（Hinge1/Hinge3: -Y 轴，Hinge2: +Y 轴）
- 展开动画流畅（400 帧）
- 无可见碰撞问题

### ✅ 圆形部署验证
- 6 个 rib 末端在完全展开时形成完美圆形
- 圆直径：20.37 cm（link 长度 0.3m，hub 半径 6cm）
- 验证脚本：`calculate_deployed_circle.py`

### ✅ 完整展开动画
- 静态阶段（5 秒）：初始状态观察
- 展开阶段（~13 秒）：关节插值从 max 到 min
- 保持阶段（20 秒）：展开后位置保持
- 循环播放：回到展开状态
- 坐标系可视化：Body frame（红=X，绿=Y，蓝=Z）

### ✅ 运动学计算
- UmbrellaRib.get_anchor_position()：计算锚点世界坐标
- UmbrellaRib.get_deployment_ratio()：计算展开比例
- UmbrellaRib.is_fully_deployed()：检查展开状态

### ✅ 参数完全可配置
- ✅ 所有关节参数从配置文件读取
- ✅ 所有反射面参数从配置文件读取
- ✅ 所有几何参数从配置文件读取
- ✅ 移除所有硬编码参数
- ✅ 测试验证自定义参数生效

### ✅ 反射面渲染
- ✅ 金色半透明反射面
- ✅ 双面渲染（从两面都可见）
- ✅ 抛物面形状拟合
- ✅ 可配置曲率和位置
- ✅ 纯渲染物体（无碰撞）

---

## 待实现功能

### 🔴 高优先级

1. **Rib末端 2 DOF 关节**
   - 在rib_0末端添加2 DOF关节（Y轴和Z轴旋转）
   - 实现关节控制接口
   - 关节参数配置化
   - 连接机械臂与AstroMesh

2. **系统集成**
   - 集成展开、反射面、关节控制
   - 完整任务演示脚本

### 🟡 中优先级

3. **锁止机制增强**
   - 添加高阻尼锁止选项（当前使用范围限制）
   - 或者位置控制 actuator

### 🟢 低优先级

4. **文档和示例更新**
   - 添加使用教程
   - 添加参数配置示例
   - 创建视频演示

---

## 开发路线图（更新版）

### 当前阶段：Phase 1-3 完成 - 独立 AstroMesh 系统（100%）

#### 目标
完善独立的 AstroMesh 展开系统

#### 已完成
- ✅ 完整的展开动画（静态 + 展开 + 保持）
- ✅ 坐标系可视化
- ✅ Hub 坐标系信息打印
- ✅ 圆形部署验证
- ✅ 碰撞过滤启用
- ✅ 反射面系统完整实现
- ✅ 双面渲染支持
- ✅ 参数完全可配置

---

### Phase 2: 物理与碰撞 ✅ 100% 完成

#### 目标
完善物理仿真和碰撞处理

#### 已完成
- ✅ 启用碰撞过滤（135 个排除标签）
- ✅ 验证动画运行正常
- ✅ 关节参数完全可配置（stiffness, damping）
- ✅ 所有关节范围从配置文件读取

---

### Phase 3: 反射面绘制 ✅ 100% 完成

#### 目标
实现反射面网格生成和绘制

#### 已完成
- ✅ reflector_mesh.py 模块实现
- ✅ 椭圆抛物面拟合算法
- ✅ 三角网格生成器
- ✅ MuJoCo mesh asset 生成
- ✅ 双面渲染支持
- ✅ 半透明材质渲染
- ✅ 完全可配置的反射面参数
- ✅ `examples/31_astromesh_reflector.py` 完整演示

---

### 后续阶段：Phase 4 - Rib末端 2 DOF 关节

#### 目标
在rib末端添加2 DOF关节，控制AstroMesh指向

#### 任务清单

- [ ] **2 DOF 关节建模**
  - [ ] 在rib_0末端添加2 DOF关节
  - [ ] 设置关节轴（Y轴和Z轴）和角度限制
  - [ ] AstroMesh Hub作为关节的子body

- [ ] **参数配置化**
  - [ ] 在AstroMeshConfig添加关节参数
  - [ ] 从配置文件读取关节范围和物理参数

- [ ] **关节控制**
  - [ ] 实现关节位置控制接口
  - [ ] 测试关节指向（俯仰和偏航）

#### 交付物
- 2 DOF 关节模型
- 关节控制测试
- 配置参数集成

---

## 关键里程碑（更新）

| 里程碑 | 状态 | 完成标志 | 备注 |
|--------|------|----------|------|
| M1: 连杆展开 | ✅ 完成 | 6 个连杆正常展开 | 已验证 |
| M2: 圆形部署 | ✅ 完成 | 末端在正圆形上 | 直径 20.37 cm |
| M3: 展开动画 | ✅ 完成 | 完整三阶段动画 | examples/30_astromesh_demo.py |
| M4: 运动学计算 | ✅ 完成 | 锚点位置计算 | UmbrellaRib 类 |
| M5: 参数配置化 | ✅ 完成 | 示例使用配置 | examples/30_astromesh_demo.py |
| M6: 碰撞过滤 | ✅ 完成 | 135 个排除标签 | 已启用 |
| M7: 反射面绘制 | ✅ 完成 | 半透明反射面正确渲染 | 100% |
| M8: 双面渲染 | ✅ 完成 | 反射面从两面都可见 | 100% |
| M9: 参数完全可配置 | ✅ 完成 | 所有参数从配置文件读取 | 100% |
| M10: Rib末端 2 DOF 关节 | ✅ 完成 | 关节指向控制正常 | 100% |
| M11: 完整系统集成 | ❌ 未开始 | 32号演示运行正常 | 0% |
| M12: 发布就绪 | ⚠️ 待完善 | 文档齐全，示例可运行 | 90% |

---

## 技术难点与解决方案

### 难点1：参数硬编码（已解决✅）
**问题**: Builder 中 hinge 范围等参数硬编码，配置文件中的参数未被使用

**解决方案** (已完成):
- ✅ 在 `AstroMeshConfig` 中添加所有可配置参数
- ✅ Builder 从 `self.config` 读取所有参数
- ✅ 移除所有硬编码值
- ✅ 测试验证自定义参数生效

### 难点2：碰撞过滤未启用（已解决✅）
**问题**: `_add_collision_filtering()` 方法存在但从未被调用

**解决方案** (已完成):
- ✅ 在 `_build_xml()` 中调用 `_add_collision_filtering()`
- ✅ 排除不同 rib 之间的连杆碰撞
- ✅ 保持同 rib 内的连杆碰撞
- ✅ 生成 135 个碰撞排除标签

### 难点3：反射面单面渲染（已解决✅）
**问题**: 网格只渲染正面，从背面看显示为透明

**解决方案** (已完成):
- ✅ 修改网格生成器，为每个三角形添加反向副本
- ✅ 确保反射面从两面都可见

### 难点4：反射面动态更新
**问题**: MuJoCo 不支持运行时修改 mesh

**解决方案**:
- 方案A：预计算展开后的反射面形状（静态）✅ 已实现
- 方案B：在 viewer 渲染回调中动态绘制（OpenGL）

**推荐**: 方案A（优先）+ 方案B（增强）

### 难点5：UmbrellaRib 简化模型
**问题**: UmbrellaRib.get_anchor_position() 使用简化模型（3 段连杆视为单直线）

**解决方案**:
- 当前简化模型适用于展开状态
- 如需更高精度，实现完整运动学（考虑每段连杆的旋转）

---

## 参数配置示例（实际工作配置）

```python
from spacedyn.models.astromesh_config import AstroMeshConfig, UmbrellaRibConfig
from spacedyn.mujoco.umbrella_builder import create_umbrella_astromesh_model

# 伞式连杆配置（30号演示使用的值）
rib_config = UmbrellaRibConfig(
    link1_length=0.30,      # 近端段长度 [m]
    link2_length=0.30,      # 中段长度 [m]
    link3_length=0.30,      # 远端段长度 [m]

    link_radius=0.015,     # 截面半径 [m] (1.5cm)
    link_mass=0.05,        # [kg] 每个连杆

    # 注意：UmbrellaRibConfig 中的 hinge*_angle_range 已废弃
    # 实际关节范围由 AstroMeshConfig 中的 hinge*_range 控制
)

# AstroMesh 配置（包含所有可配置参数）
config = AstroMeshConfig(
    # 尺寸参数
    reflector_major_axis=1.2,      # 长轴 [m]
    reflector_minor_axis=0.6,      # 短轴 [m]

    # 连杆配置
    ribs_count=6,
    rib_config=rib_config,

    # Hub 参数
    hub_radius=0.06,               # Hub 半径 [m] (6cm)
    hub_mass=0.2,                   # Hub 质量 [kg]

    # 关节参数（从配置文件读取）
    hinge1_range=(1.3, 3.0),    # Hinge1: Hub->Link1
    hinge2_range=(3.6, 6.5),    # Hinge2: Link1->Link2
    hinge3_range=(3.2, 6.5),    # Hinge3: Link2->Link3
    hinge_ref=1.5,                 # 参考角度
    hinge_stiffness=10.0,           # 关节刚度 [N·m/rad]
    hinge_damping=20.0,             # 关节阻尼 [N·m·s/rad]

    # 反射面参数（从配置文件读取）
    # 注意：当前实现使用圆形正圆抛物面，非椭圆
    reflector_center_z=-0.18,        # 反射面圆心Z [m]
    reflector_radius=0.9,            # 反射面半径 [m] (圆形，非椭圆)
    reflector_curvature=-0.3,         # 抛物面曲率
    reflector_adjusted_center_z=-0.03, # Z中心调整 [m]
    reflector_radial_segments=20,    # 径向分段数
    reflector_angular_segments=30,   # 角度分段数

    # Anchor 参数（从配置文件读取）
    anchor_radius=0.02,             # Anchor半径 [m]
    anchor_mass=0.01,               # Anchor质量 [kg]

    # 材质颜色
    mesh_rgba=(1.0, 0.84, 0.0, 0.3), # 金色，30%透明
)

# 创建模型
model = create_umbrella_astromesh_model(config)
```

---

## 成功标准（更新版）

### 技术标准
- [x] 6 个连杆能正确展开
- [x] 6 个锚点展开后形成圆形分布
- [x] 展开动画流畅（静态 + 展开 + 保持）
- [x] 运动学计算正确
- [x] 参数在所有文件中一致（移除硬编码）
- [x] 反射面正确拟合锚点并渲染
- [x] 反射面支持双面渲染
- [x] 所有参数可通过配置文件调整
- [ ] Rib末端 2 DOF 关节运动平滑
- [ ] 无碰撞干涉

### 质量标准
- [ ] 代码覆盖率 ≥ 60%
- [x] 所有测试通过
- [x] 文档完整且准确
- [x] 示例脚本可直接运行

### 可用性标准
- [x] 用户能在 5 分钟内运行示例（30/31号演示）
- [x] 参数修改简单直观
- [x] 错误信息清晰明确

---

## 文件结构（当前）

```
spacedyn/
├── models/
│   ├── astromesh_config.py       # ✅ AstroMesh + UmbrellaRib 配置（完全可配置）
│   ├── umbrella_rib.py           # ✅ UmbrellaRib 模型（运动学）
│   └── astromesh_truss.py        # ⚠️ 旧的 TrussSegment（废弃）
├── mujoco/
│   ├── umbrella_builder.py       # ✅ 伞式肋构建器（使用配置参数）
│   └── astromesh_builder.py      # ⚠️ 旧的构建器（废弃）
└── utils/
    └── reflector_mesh.py          # ✅ 反射面网格生成模块（含双面渲染）

examples/
├── 29_space_robot_demo.py         # ✅ 太阳翼+机械臂演示
├── 30_astromesh_demo.py          # ✅ 基础演示（无反射面）
├── 31_astromesh_reflector.py      # ✅ 反射面演示
├── 32_full_system_demo.py        # ❌ 完整系统演示（29+30+31+2 DOF关节）
└── 33_rib_joints_demo.py        # ✅ Rib末端2 DOF关节演示

tests/
└── test_umbrella_rib.py           # ✅ 连杆模型测试

scripts/
├── calculate_deployed_circle.py  # ✅ 圆形部署验证
├── analyze_reflector.py         # ✅ 反射面分析
└── ...
```

---

## 总结

### 已完成（Phase 1-3 ✅ 100%）
- ✅ 伞式连杆基础结构（3 段铰链）
- ✅ MuJoCo 模型构建（`UmbrellaAstroMeshBuilder`）
- ✅ UmbrellaRib 运动学模型
- ✅ 参数化配置类（`UmbrellaRibConfig` 和 `AstroMeshConfig`）
- ✅ 完整展开动画（`examples/30_astromesh_demo.py`）
- ✅ 圆形部署验证（20.37 cm 直径）
- ✅ 碰撞过滤（135 个排除标签）
- ✅ 反射面系统（**圆形正圆抛物面**拟合 + 网格生成）
- ✅ 双面渲染支持
- ✅ 所有参数完全可配置（移除所有硬编码）
- ✅ 金色半透明反射面（30% 透明度）

### 待完成
- 🚧 完整系统集成（29+30+31+33号演示集成 - 0%完成）
- ✅ 创建统一的MuJoCo模型构建器（IntegratedAstroMeshSystemBuilder）
- ✅ 实现space robot + AstroMesh集成
- ⚠️ 将32号演示更新使用新构建器
- 📄 集成测试报告
- 📄 用户使用文档

### 关键成就
1. ✅ 所有硬编码参数已移至配置文件
2. ✅ 参数可完全通过配置文件调整
3. ✅ 反射面支持双面渲染
4. ✅ 独立 AstroMesh 系统完整可运行
5. ✅ 29号演示（太阳翼+机械臂）已完成
6. ✅ Phase 4: Rib末端 2 DOF 关节完成
7. ✅ Phase 6: 统一系统构建器完成
8. ✅ 集成系统测试通过（test_integrated_builder.py）

---

**文档版本**: v6.7 (Phase 6 推进 - 统一系统构建器完成)
**创建日期**: 2026-02-19
**最后更新**: 2026-02-21
**维护者**: AstroMesh 开发团队
