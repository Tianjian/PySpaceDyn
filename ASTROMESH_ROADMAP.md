# AstroMesh 反射天线开发路线图（简化版 - 雨伞式设计）

## 项目概述

在机械臂末端集成一个 3 DOF 关节，连接 AstroMesh 反射天线（0.6m × 1.2m 椭圆轮廓），采用**雨伞式折叠结构**，实现可展开天线的建模、仿真和可视化。

**设计理念**：
- **雨伞式桁架**：6个多节铰链连杆从Hub辐射展开
- **锁止机制**：连杆展开后锁定在特定角度，形成近似椭圆的锚点分布
- **弹性反射面**：仅视觉绘制，不参与物理仿真，展开后根据锚点位置拟合曲面

---

## 技术规格

### AstroMesh 天线参数
|| 参数 | 值 |
||------|-----|
|| 反射面尺寸 | 0.6m（短轴）× 1.2m（长轴） |
|| 连杆数量 | 6 个雨伞式连杆 |
|| 每个连杆段数 | 3-4 段铰链结构 |
|| 展开角度 | 0° → 150-180°（每段） |
|| 折叠比 | 8:1 - 10:1 |
|| 反射网类型 | 金属编织网（半透明，仅视觉） |
|| 锁止方式 | 末端关节高阻尼或位置控制 |

### 末端 3 DOF 关节
|| 关节 | 旋转轴 | 角度范围 | 功能 |
||------|--------|----------|------|
|| Joint 1 | X轴 (Roll) | [-180°, 180°] | 滚转控制 |
|| Joint 2 | Y轴 (Pitch) | [-90°, +90°] | 俯仰控制 |
|| Joint 3 | Z轴 (Yaw) | [-180°, 180°] | 偏航控制 |

---

## 现有实现与新设计的Gap分析

### 现有实现概述

当前代码库中已存在部分AstroMesh实现：

1. **`spacedyn/models/astromesh_config.py`**
   - 包含 `AstroMeshConfig` 和 `TrussSegmentConfig`
   - 参数偏向"环形桁架+分段"设计

2. **`spacedyn/models/astromesh_truss.py`**
   - 包含 `TrussSegment` 和 `AstroMeshTruss` 类
   - 设计理念：环形桁架（多个segment组成环）

3. **`spacedyn/mujoco/astromesh_builder.py`**
   - 包含 `AstroMeshBuilder` 类
   - 当前实现：Hub + 6个radial_segment + 6个ring_link
   - 方法：`_add_radial_segment()`, `_add_simple_ring()`

### Gap对比分析

| 方面 | 现有实现 | 新设计（雨伞式） | Gap描述 |
|------|----------|------------------|---------|
| **桁架结构** | Hub + 6个单段radial_segment + 6个ring_link（无物理连接） | Hub + 6个多节铰链连杆 | 现有是单段连杆，新设计是3段铰链连杆 |
| **层级关系** | segment直接连接Hub，ring_link独立（worldbody子body） | link1→link2→link3（层级清晰） | 现有ring_link无物理连接，新设计全层级 |
| **锁止机制** | 无锁止，只有hinge关节 | 末端有lock_joint（高阻尼） | 现有缺少锁止机制 |
| **反射面** | 尝试物理仿真（mesh + 约束） | 仅视觉绘制（不参与物理） | 现有试图用物理仿真，复杂且不稳定 |
| **关节数量** | 6个hinge（segment_joint） | 18个hinge + 6个lock = 24个 | 新设计关节数量更多，但功能更合理 |
| **自碰撞** | 未处理 | 需要添加碰撞过滤 | 两者都需要实现 |
| **锚点** | connection_node（sphere geom） | 末端link3的anchor点（sphere geom） | 概念类似，新设计更明确 |

### 具体代码Gap

#### 1. 配置类 (`astromesh_config.py`)

**现有代码**：
```python
@dataclass
class TrussSegmentConfig:
    """单个truss segment的配置（环形设计）"""
    index: int
    segment_length: float
    link1_length: float = 0.3
    link2_length: float = 0.3
    link3_length: float = 0.4  # 用于cross-brace
    ...
```

**新设计需要**：
```python
@dataclass
class UmbrellaRibConfig:
    """雨伞式连杆配置（层级设计）"""
    link1_length: float = 0.25  # 近端段
    link2_length: float = 0.25  # 中段
    link3_length: float = 0.25  # 远端段
    hinge1_angle_range: Tuple[float, float] = (0.0, 2.5)
    hinge2_angle_range: Tuple[float, float] = (0.0, 2.5)
    lock_joint_type: str = "high_damping"
    lock_joint_damping: float = 500.0
    ...
```

**Gap**：
- 需要新增 `UmbrellaRibConfig` 类
- `TrussSegmentConfig` 可保留但标记为废弃

#### 2. 模型类 (`astromesh_truss.py`)

**现有代码**：
```python
class TrussSegment:
    """单个truss segment（环形设计）"""
    def __init__(self, config: TrussSegmentConfig):
        self.link1_length = config.link1_length
        self.link2_length = config.link2_length
        self.link3_length = config.link3_length  # cross-brace
```

**新设计需要**：
```python
class UmbrellaRib:
    """雨伞式连杆（层级设计）"""
    def __init__(self, config: UmbrellaRibConfig, index: int):
        self.link1_length = config.link1_length
        self.link2_length = config.link2_length
        self.link3_length = config.link3_length  # 真正的第三段
        self.hinge1_range = config.hinge1_angle_range
        self.hinge2_range = config.hinge2_angle_range
```

**Gap**：
- 需要新增 `UmbrellaRib` 类
- `TrussSegment` 和 `AstroMeshTruss` 可保留但标记为废弃

#### 3. Builder类 (`astromesh_builder.py`)

**现有代码**：
```python
def _add_hub_with_truss(self):
    """Hub + 6个radial_segment"""
    self.xml_parts.append('    <body name="hub" pos="0 0 0">')
    for i in range(num_segments):
        self._add_radial_segment(i, num_segments)
    self.xml_parts.append('    </body>')
    self._add_simple_ring(num_segments)  # 独立的ring_link

def _add_radial_segment(self, index, num_segments):
    """单段连杆（直接连接hub）"""
    # 单个body，一个hinge joint
    self.xml_parts.append(f'      <body name="segment_{index}" pos="0 0 0">')
    self.xml_parts.append(f'        <joint name="segment_{index}_joint" .../>')
    self.xml_parts.append(f'        <geom .../>')
    self.xml_parts.append('      </body>')
```

**新设计需要**：
```python
def _add_hub_with_truss(self):
    """Hub + 6个多节铰链连杆"""
    self.xml_parts.append('    <body name="hub" pos="0 0 0">')
    for i in range(num_segments):
        self._add_umbrella_rib(i, num_segments)
    self.xml_parts.append('    </body>')

def _add_umbrella_rib(self, rib_index, total_ribs):
    """多节铰链连杆（3层body）"""
    # Rib 0 (hub的子body)
    self.xml_parts.append(f'      <body name="rib_{rib_index}_link1" ...>')
    self.xml_parts.append(f'        <joint name="rib_{rib_index}_hinge1" .../>')
    self.xml_parts.append(f'        <geom .../>')

    # Rib 1 (link1的子body)
    self.xml_parts.append(f'        <body name="rib_{rib_index}_link2" ...>')
    self.xml_parts.append(f'          <joint name="rib_{rib_index}_hinge2" .../>')
    self.xml_parts.append(f'          <geom .../>')

    # Rib 2 (link2的子body)
    self.xml_parts.append(f'          <body name="rib_{rib_index}_link3" ...>')
    self.xml_parts.append(f'            <joint name="rib_{rib_index}_lock_joint" .../>')
    self.xml_parts.append(f'            <geom .../>')
    self.xml_parts.append(f'            <geom name="rib_{rib_index}_anchor" type="sphere" .../>')
    self.xml_parts.append(f'          </body>')
    self.xml_parts.append(f'        </body>')
    self.xml_parts.append(f'      </body>')
```

**Gap**：
- 需要实现 `_add_umbrella_rib()` 方法
- 需要删除/废弃 `_add_radial_segment()` 和 `_add_simple_ring()`
- 需要添加碰撞过滤配置

#### 4. 反射面绘制

**现有代码**：
```python
def _add_reflector_mesh(self):
    """物理仿真的反射面（复杂）"""
    self.xml_parts.append('    <body name="reflector_mesh_body" ...>')
    self.xml_parts.append('      <geom name="reflector_mesh_geom" type="mesh" .../>')
    # 需要添加约束、弹簧等（未实现）
```

**新设计需要**：
```python
def _add_reflector_mesh(self):
    """视觉绘制的反射面（静态）"""
    # 1. 计算展开后的锚点位置
    anchor_positions = self._calculate_deployed_anchor_positions()

    # 2. 生成反射面网格
    vertices, faces = self.reflector_mesh.generate_from_anchors(anchor_positions)

    # 3. 添加mesh asset
    self.xml_parts.append(f'    <mesh name="reflector_mesh" .../>')

    # 4. 添加geom（使用mesh asset）
    self.xml_parts.append('    <body name="reflector_mesh_body" ...>')
    self.xml_parts.append('      <geom name="reflector_mesh_geom" type="mesh" .../>')
    self.xml_parts.append('    </body>')
```

**Gap**：
- 需要新增 `spacedyn/utils/reflector_mesh.py` 模块
- 需要实现 `ParaboloidFitter`, `MeshGenerator`, `ReflectorMesh` 类
- 需要实现 `_calculate_deployed_anchor_positions()` 方法

### 迁移策略

#### 选项A：完全重写（推荐）

**优点**：
- 代码结构清晰，无历史包袱
- 新设计与旧设计完全不兼容，重写更简洁

**缺点**：
- 需要删除现有代码
- 可能影响已有的测试/示例

**步骤**：
1. 备份现有实现
2. 删除 `TrussSegment`、`AstroMeshTruss` 类
3. 标记 `TrussSegmentConfig` 为废弃
4. 实现 `UmbrellaRib`、`UmbrellaRibConfig`
5. 重写 `AstroMeshBuilder` 中的方法

#### 选项B：渐进式迁移

**优点**：
- 保留现有代码，便于对比
- 可以逐步验证新设计

**缺点**：
- 代码冗余
- 维护两套实现

**步骤**：
1. 保留 `TrussSegment` 等，添加 `@deprecated` 装饰器
2. 新增 `UmbrellaRib` 类
3. 在 `AstroMeshBuilder` 中添加新方法，保留旧方法
4. 逐步迁移示例代码使用新方法
5. 最后删除旧代码

### 建议的迁移计划

**采用选项A（完全重写）**，具体步骤：

1. **Phase 0: 备份与清理**（0.5天）
   - [ ] 备份 `astromesh_config.py`, `astromesh_truss.py`, `astromesh_builder.py`
   - [ ] 删除 `_add_radial_segment()`, `_add_simple_ring()`
   - [ ] 标记 `TrussSegmentConfig` 为废弃

2. **Phase 1: 实现新配置类**（0.5天）
   - [ ] 添加 `UmbrellaRibConfig` 类
   - [ ] 更新 `AstroMeshConfig` 添加 `rib_config` 字段

3. **Phase 2: 实现新模型类**（1天）
   - [ ] 添加 `UmbrellaRib` 类
   - [ ] 删除 `TrussSegment`、`AstroMeshTruss` 类

4. **Phase 3: 重写Builder**（1天）
   - [ ] 实现 `_add_umbrella_rib()` 方法
   - [ ] 添加碰撞过滤配置
   - [ ] 实现 `_calculate_deployed_anchor_positions()`

5. **Phase 4: 反射面模块**（2天）
   - [ ] 创建 `spacedyn/utils/reflector_mesh.py`
   - [ ] 实现 `ParaboloidFitter`、`MeshGenerator`、`ReflectorMesh`

6. **Phase 5: 验证与测试**（1天）
   - [ ] 更新测试用例
   - [ ] 更新示例代码
   - [ ] 性能测试

**总计**：约6天完成迁移

### 风险与缓解

| 风险 | 影响 | 缓解措施 |
|------|------|----------|
| 现有代码被破坏 | 需要重新实现 | 先完整备份，再删除 |
| 新设计仍不理想 | 浪费时间 | 先用最小原型验证 |
| 迁移时间过长 | 延误整体进度 | 分阶段迁移，保留快速回滚能力 |

---

## 设计细节

### 雨伞式连杆结构

#### 连杆组成
每个连杆（umbrella rib）由3-4段铰链连杆组成：

```
Hub
  │
  ├─ Rib 1: Link1 ──[hinge1]── Link2 ──[hinge2]── Link3 ──[lock_joint]── Anchor Point
  ├─ Rib 2: Link1 ──[hinge1]── Link2 ──[hinge2]── Link3 ──[lock_joint]── Anchor Point
  └─ Rib 3: Link1 ──[hinge1]── Link2 ──[hinge2]── Link3 ──[lock_joint]── Anchor Point
    (Ribs 4-6 类似)
```

#### 连杆参数
```python
@dataclass
class UmbrellaRibConfig:
    """单个雨伞式连杆配置"""
    # 每段长度 [m]
    link1_length: float = 0.25  # 近端段
    link2_length: float = 0.25  # 中段
    link3_length: float = 0.25  # 远端段

    # 铰链关节参数
    hinge1_angle_range: Tuple[float, float] = (0.0, 2.5)      # [0°, 143°]
    hinge2_angle_range: Tuple[float, float] = (0.0, 2.5)      # [0°, 143°]

    # 末端锁止关节
    lock_joint_type: str = "position"  # "position" 或 "high_damping"
    lock_joint_target_angle: float = 2.5  # 锁止角度
    lock_joint_damping: float = 500.0  # 高阻尼锁止

    # 初始折叠状态
    initial_angle_offset: float = 0.0  # 每个连杆的初始角度偏移
```

#### 关节铰链布局
```
侧视图（单个连杆）：

Hub中心
  │
  ├───Link1 (link1_length)
  │   │
  │   └─[hinge1] (绕Y轴旋转)
  │
  └───Link2 (link2_length)
      │
      └─[hinge2] (绕Y轴旋转)

          └───Link3 (link3_length)
              │
              └─[lock_joint] (锁止)
                  │
                  └─ Anchor Point (反射面锚点)
```

#### 6个连杆的空间分布
- 连杆围绕Hub均匀分布，间隔60°
- 每个连杆的初始角度偏移：`initial_angle_offset = i * 60°`
- 展开后，6个Anchor Point形成近似椭圆形的锚点分布

---

### 锁止机制设计

#### 方案A：位置控制锁止
```xml
<joint name="rib_0_lock_joint" type="hinge" axis="0 1 0"
       range="0.0 3.0" stiffness="100.0" damping="10.0"/>
<actuator name="rib_0_lock_actuator" joint="rib_0_lock_joint" gear="1000"/>
```
- 使用actuator控制关节位置到`lock_joint_target_angle`
- 展开完成后，actuator保持目标角度

#### 方案B：高阻尼锁止（推荐）
```xml
<joint name="rib_0_lock_joint" type="hinge" axis="0 1 0"
       range="0.0 3.0" stiffness="10.0" damping="500.0"/>
```
- 末端关节设置极高的damping（500-1000）
- 展开后，高阻尼使关节难以移动，类似锁止
- 不需要额外的actuator

---

### 反射面绘制（不物理仿真）

#### 原理
- 反射面**仅参与视觉渲染**，不参与物理碰撞和动力学
- 展开后，根据6个Anchor Point的位置拟合椭圆抛物面
- 生成三角网格，作为MuJoCo的mesh asset绘制

#### 曲面拟合算法

**方案1：椭圆抛物面拟合**
```python
def fit_paraboloid(anchor_positions):
    """
    拟合椭圆抛物面: z = z0 + ax² + by² + cxy

    Args:
        anchor_positions: 6个锚点的世界坐标 [(x1,y1,z1), ..., (x6,y6,z6)]

    Returns:
        拟合参数 (z0, a, b, c)
    """
    # 构建超定方程组
    X = []
    y = []
    for x, yi, zi in anchor_positions:
        X.append([1, x**2, yi**2, x*yi])
        y.append(zi)

    X = np.array(X)
    y = np.array(y)

    # 最小二乘拟合
    params, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return params  # (z0, a, b, c)
```

**方案2：三角网格插值**
```python
from scipy.interpolate import griddata

def generate_mesh_grid(anchor_positions, nx=20, ny=20):
    """
    根据锚点生成三角网格

    Args:
        anchor_positions: 6个锚点坐标
        nx, ny: 网格分辨率

    Returns:
        vertices: 网格顶点列表
        faces: 网格面片列表
    """
    # 锚点作为插值点
    points = np.array([(x, y) for x, y, z in anchor_positions])
    values = np.array([z for x, y, z in anchor_positions])

    # 目标网格（椭圆边界）
    a = 0.6  # 半长轴
    b = 0.3  # 半短轴

    # 生成椭圆内的网格点
    theta = np.linspace(0, 2*np.pi, nx)
    r = np.linspace(0, 1, ny)
    T, R = np.meshgrid(theta, r)

    X = a * R * np.cos(T)
    Y = b * R * np.sin(T)

    # 插值Z值
    Z = griddata(points, values, (X, Y), method='cubic')

    # 生成顶点和面片
    vertices = []
    faces = []

    # ... 网格生成逻辑 ...

    return vertices, faces
```

#### MuJoCo Mesh Asset
```python
def create_reflector_mesh_asset(vertices, faces):
    """创建MuJoCo mesh asset XML"""
    vertex_str = ' '.join([f"{x:.4f} {y:.4f} {z:.4f}" for x, y, z in vertices])
    face_str = ' '.join([f"{i} {j} {k}" for i, j, k in faces])

    xml = f'<mesh name="reflector_mesh" vertex="{vertex_str}" face="{face_str}"/>'
    return xml
```

#### 反射面动态更新
```python
class ReflectorMeshUpdater:
    """反射面动态更新器"""

    def __init__(self, model, data, mesh_name="reflector_mesh"):
        self.model = model
        self.data = data
        self.mesh_name = mesh_name

    def update_from_anchors(self, anchor_body_ids):
        """
        从锚点位置更新反射面网格

        Args:
            anchor_body_ids: 6个锚点body的ID列表
        """
        # 获取锚点世界坐标
        anchor_positions = []
        for body_id in anchor_body_ids:
            x = self.data.xpos[body_id, 0]
            y = self.data.xpos[body_id, 1]
            z = self.data.xpos[body_id, 2]
            anchor_positions.append((x, y, z))

        # 拟合曲面
        vertices, faces = generate_mesh_grid(anchor_positions)

        # 更新MuJoCo mesh
        # 注意：MuJoCo不支持运行时修改mesh
        # 替代方案：使用动态渲染或更新viewer的mesh
```

**注意**：MuJoCo不支持运行时修改mesh，因此反射面绘制有几种实现方式：

1. **静态Mesh**：预计算展开后的反射面形状，直接绘制
2. **自定义渲染**：在viewer的渲染回调中动态绘制反射面
3. **Geom替换**：每帧更新mesh geom（需重新加载模型，性能差）

推荐：**方案1（静态Mesh）** + **方案2（增强视觉）**

---

## 开发路线图

### Phase 1: 雨伞式桁架基础（预计 1-2 天）

#### 目标
实现雨伞式连杆结构和展开动画

#### 任务清单

- [ ] **1.1 更新配置类**
  - [ ] 在 `spacedyn/models/astromesh_config.py` 中添加 `UmbrellaRibConfig`
  - [ ] 更新 `AstroMeshConfig` 添加连杆相关参数
  - [ ] 参数：连杆段数、每段长度、关节范围、锁止参数

- [ ] **1.2 创建连杆模型**
  - [ ] 在 `spacedyn/models/astromesh_truss.py` 中添加 `UmbrellaRib` 类
  - [ ] 实现3段铰链连杆结构
  - [ ] 添加锁止关节

- [ ] **1.3 MuJoCo 构建**
  - [ ] 在 `spacedyn/mujoco/astromesh_builder.py` 中实现 `_add_umbrella_rib()`
  - [ ] Hub + 6个连杆的body/joint/geom生成
  - [ ] 锁止关节配置（高阻尼或位置控制）

- [ ] **1.4 展开测试**
  - [ ] 创建 `examples/30_umbrella_demo.py`
  - [ ] 测试连杆展开动画
  - [ ] 验证锁止机制

#### 交付物
- `UmbrellaRibConfig` 配置类
- `UmbrellaRib` 模型类
- 连杆展开测试脚本

---

### Phase 2: 反射面绘制（预计 2-3 天）

#### 目标
实现反射面网格生成和绘制

#### 任务清单

- [ ] **2.1 曲面拟合算法**
  - [ ] 实现 `fit_paraboloid()` - 椭圆抛物面拟合
  - [ ] 实现 `generate_mesh_grid()` - 三角网格生成
  - [ ] 单元测试验证拟合精度

- [ ] **2.2 反射面Mesh生成**
  - [ ] 在 `spacedyn/mujoco/astromesh_builder.py` 添加 `_generate_reflector_mesh()`
  - [ ] 根据展开后的锚点位置生成mesh
  - [ ] 生成MuJoCo mesh asset XML

- [ ] **2.3 反射面渲染**
  - [ ] 添加半透明材质设置
  - [ ] 在animation.py中添加反射面绘制回调
  - [ ] 验证视觉效果

- [ ] **2.4 锚点位置查询**
  - [ ] 实现获取6个锚点世界坐标的函数
  - [ ] 测试锚点位置随展开的变化

#### 交付物
- 曲面拟合算法模块
- 反射面mesh生成器
- 带反射面的完整演示

---

### Phase 3: 3 DOF 末端关节（预计 1 天）

#### 目标
创建连接机械臂与AstroMesh的3 DOF关节

#### 任务清单

- [ ] **3.1 3 DOF 关节建模**
  - [ ] 在 `AstroMeshBuilder` 添加末端3 DOF关节
  - [ ] 设置关节轴和角度限制
  - [ ] Hub作为末端关节的子body

- [ ] **3.2 关节控制**
  - [ ] 实现关节位置控制接口
  - [ ] 测试关节指向

#### 交付物
- 3 DOF 关节模型
- 关节控制测试

---

### Phase 4: 集成与测试（预计 2-3 天）

#### 目标
集成到机械臂系统并完整测试

#### 任务清单

- [ ] **4.1 独立AstroMesh演示**
  - [ ] 完善 `examples/30_astromesh_demo.py`
  - [ ] 完整的展开 + 反射面绘制动画
  - [ ] 参数调整和优化

- [ ] **4.2 机械臂集成**
  - [ ] 复制 `examples/29_3d_animation_demo.py` 到 `examples/31_astromesh_robot_demo.py`
  - [ ] 在机械臂末端添加AstroMesh
  - [ ] 展开动画阶段：
    - Phase 1-6: 原有太阳能板和机械臂
    - Phase 7: 连杆展开 (10s)
    - Phase 8: 反射面绘制 (3s)
    - Phase 9: 3 DOF 指向调整 (5s)
    - Phase 10: 最终稳定 (5s)

- [ ] **4.3 碰撞检测**
  - [ ] 连杆与机械臂/太阳能板的碰撞检查
  - [ ] 添加碰撞过滤（连杆间不需要碰撞）

- [ ] **4.4 性能优化**
  - [ ] 关节阻尼参数调优
  - [ ] 展开轨迹平滑
  - [ ] 反射面网格密度优化

#### 交付物
- `examples/30_astromesh_demo.py`
- `examples/31_astromesh_robot_demo.py`
- 完整的10阶段动画
- 性能测试报告

---

### Phase 5: 文档与示例（预计 1-2 天）

#### 目标
完善文档和使用示例

#### 任务清单

- [ ] **5.1 API文档**
  - [ ] `AstroMeshConfig` 参数说明
  - [ ] `UmbrellaRib` 类文档
  - [ ] 反射面拟合算法文档

- [ ] **5.2 使用示例**
  - [ ] 快速开始指南
  - [ ] 参数调整示例
  - [ ] 自定义反射面示例

- [ ] **5.3 视频演示**
  - [ ] 录制完整动画
  - [ ] 添加截图到文档

#### 交付物
- 完整的API文档
- 使用示例和教程
- 演示视频和截图

---

## 文件结构规划

```
spacedyn/
├── models/
│   ├── astromesh_config.py       # AstroMesh + UmbrellaRib 配置
│   └── astromesh_truss.py         # UmbrellaRib 模型
├── mujoco/
│   ├── astromesh_builder.py       # MuJoCo 构建器（更新）
│   └── astromesh_animator.py      # 反射面绘制更新
└── utils/
    └── reflector_mesh.py          # 反射面网格生成模块（新增）

examples/
├── 30_astromesh_demo.py          # 独立 AstroMesh 演示
└── 31_astromesh_robot_demo.py    # AstroMesh + 机械臂集成演示

tests/
├── test_umbrella_rib.py           # 连杆模型测试
└── test_reflector_mesh.py        # 反射面网格测试

docs/
├── astromesh_api.md               # API 文档
└── astromesh_tutorial.md          # 教程
```

---

## 关键里程碑

|| 里程碑 | 完成标志 | 预计时间 |
||--------|----------|----------|
|| M1: 连杆展开 | 6个连杆正常展开并锁止 | Phase 1 完成 |
|| M2: 反射面绘制 | 反射面正确拟合锚点并渲染 | Phase 2 完成 |
|| M3: 3 DOF 关节 | 关节指向控制正常 | Phase 3 完成 |
|| M4: 独立动画 | 完整展开+反射面动画流畅 | Phase 4.1 完成 |
|| M5: 机械臂集成 | 10阶段完整动画运行 | Phase 4.2 完成 |
|| M6: 发布就绪 | 文档齐全，示例可运行 | Phase 5 完成 |

---

## 技术难点与解决方案

### 难点1：连杆展开干涉
**问题**：6个连杆展开时可能相互碰撞

**解决方案**：
- 展开顺序：交替展开（0, 2, 4 → 1, 3, 5）
- 碰撞过滤：连杆间不检测碰撞
- 初始角度优化：连杆初始状态向Hub中心收敛

### 难点2：锚点分布不均匀
**问题**：6个锚点展开后可能偏离椭圆形状

**解决方案**：
- 调整每段连杆长度，使展开后锚点接近椭圆
- 使用优化算法调整关节角度范围
- 反射面拟合算法自动适应实际锚点位置

### 难点3：反射面动态更新
**问题**：MuJoCo不支持运行时修改mesh

**解决方案**：
- 方案A：预计算展开后的反射面形状，直接绘制静态mesh
- 方案B：在viewer的渲染回调中动态绘制（使用OpenGL）
- 推荐方案A + 可选方案B增强

### 难点4：锁止精度
**问题**：高阻尼锁止可能在运动中有微小抖动

**解决方案**：
- 展开完成后增加额外的阻尼
- 使用位置控制actuator（可选）
- 调整stiffness/damping参数平衡响应和稳定性

---

## 参数配置示例

```python
from spacedyn.models.astromesh_config import AstroMeshConfig, UmbrellaRibConfig

# 雨伞式连杆配置
rib_config = UmbrellaRibConfig(
    link1_length=0.25,      # 近端段长度 [m]
    link2_length=0.25,      # 中段长度 [m]
    link3_length=0.25,      # 远端段长度 [m]

    hinge1_angle_range=(0.0, 2.5),    # [0°, 143°]
    hinge2_angle_range=(0.0, 2.5),    # [0°, 143°]

    lock_joint_type="high_damping",   # 锁止方式
    lock_joint_damping=500.0,         # 高阻尼锁止
)

# AstroMesh 配置
astromesh_config = AstroMeshConfig(
    # 尺寸参数
    reflector_major_axis=1.2,      # 长轴 [m]
    reflector_minor_axis=0.6,      # 短轴 [m]
    truss_segments=6,               # 连杆数量

    # Hub参数
    hub_radius=0.05,               # Hub半径 [m]
    hub_mass=0.2,                   # Hub质量 [kg]

    # 反射面参数（仅视觉）
    mesh_rgba=(0.7, 0.7, 0.8, 0.5), # 反射面颜色
    mesh_opacity=0.5,               # 半透明

    # 展开参数
    deployment_duration=10.0,      # 展开时长 [s]

    # 连杆配置
    rib_config=rib_config,
)
```

---

## 成功标准

### 技术标准
- [ ] 6个连杆能正确展开并锁止
- [ ] 6个锚点展开后形成近似椭圆形分布
- [ ] 反射面正确拟合锚点并渲染
- [ ] 3 DOF 关节运动平滑
- [ ] 与机械臂集成后动画流畅（≥30 FPS）
- [ ] 无碰撞干涉

### 质量标准
- [ ] 代码覆盖率 ≥ 60%
- [ ] 所有测试通过
- [ ] 文档完整且清晰
- [ ] 示例脚本可直接运行

### 可用性标准
- [ ] 用户能在 5 分钟内运行示例
- [ ] 参数修改简单直观
- [ ] 错误信息清晰明确

---

**文档版本**: v2.0 (简化版)
**创建日期**: 2026-02-19
**最后更新**: 2026-02-19
