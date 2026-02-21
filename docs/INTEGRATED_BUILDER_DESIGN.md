# 统一MuJoCo模型构建器设计文档

## 1. 目标

创建一个新的MuJoCo模型构建器，将太空机器人（太阳翼+机械臂）和AstroMesh反射天线集成到一个统一的MuJoCo模型中，实现完整的空间任务演示。

## 2. 现有架构分析

### 2.1 太空机器人构建器 (`SolarArrayMuJoCoBuilder`)

**位置**: `spacedyn/mujoco/solar_array_builder.py`

**功能**:
- 创建浮动基座（16U CubeSat: 10cm × 20cm × 40cm）
- 添加太阳翼（左右各8面板，accordion折叠）
- 添加机械臂（可配置DOF，通常4 DOF）
- 使用`_add_solar_wing()`方法添加太阳翼
- 使用`_add_manipulator_chain()`方法添加机械臂链

**模型结构**:
```
worldbody
  └─ base (floating base)
      ├─ x_axis_body
      ├─ y_axis_body
      ├─ z_axis_body
      ├─ solar_wing_left (deployment + 7 hinges)
      ├─ solar_wing_right (deployment + 7 hinges)
      └─ arm_link_0 → arm_link_1 → arm_link_2 → arm_link_3
```

### 2.2 AstroMesh构建器 (`UmbrellaAstroMeshBuilder`)

**位置**: `spacedyn/mujoco/umbrella_builder.py`

**功能**:
- 创建Hub（圆柱体，可配置半径和质量）
- 添加6个雨伞式ribs（每ribs 3段铰链）
- 添加锚点（anchor points在ribs末端）
- 添加金色半透明反射面（圆形抛物面网格）
- 添加Rib末端2 DOF关节（Phase 4）
- 碰撞过滤（排除不同ribs之间的碰撞）

**模型结构**:
```
worldbody
  └─ hub (固定基座)
      ├─ rib_0 (link1 → link2 → link3 → anchor + 2 DOF joint)
      ├─ rib_1 (link1 → link2 → link3 → anchor + 2 DOF joint)
      ├─ ...
      └─ rib_5 (link1 → link2 → link3 → anchor + 2 DOF joint)
      └─ reflector (mesh, pure rendering)
```

**关键方法**:
- `_add_hub()`: 添加Hub body
- `_add_umbrella_rib()`: 添加单个rib（3段铰链 + anchor + 2 DOF关节）
- `_add_reflector_mesh_asset()`: 添加反射面网格
- `_add_rib_end_joints()`: 添加每个rib末端的2 DOF关节（pitch和yaw）

## 3. 集成挑战

### 3.1 坐标系对齐

**问题**:
- 太空机器人使用右手坐标系，基座在原点
- AstroMesh Hub独立建模，需要连接到机械臂末端

**解决方案**:
- 将AstroMesh Hub作为机械臂末端的子body
- 使用世界坐标系对齐（coordinate="global"）
- 添加转换joint来调整Hub姿态

### 3.2 连接方式

**选项A**: 直接连接
```
base → arm_link_0 → arm_link_1 → arm_link_2 → arm_link_3 → hub
```

**选项B**: 通过2 DOF关节连接到机械臂末端（推荐）
```
base → arm_link_0 → ... → arm_link_3 → connector_2dof_Y → connector_2dof_Z → hub
                                                            ↓
                                                rib_0, rib_1, ..., rib_5
```

每个 rib 末端(link3 anchor)也有独立的2 DOF关节用于反射面微调。

**选择**: 选项B，因为：
- 符合Phase 4的设计（2 DOF关节在rib末端用于反射面指向控制）
- 连接器2 DOF关节用于整体AstroMesh指向控制
- 实现两层控制：粗调（连接器关节）+ 精调（rib末端关节）
- 更加真实

### 3.3 模型参数传递

**问题**:
- 两个构建器使用不同的配置类
- `SolarArraySatellite` vs `AstroMeshConfig`

**解决方案**:
- 创建新的统一配置类 `IntegratedSystemConfig`
- 包含两个子配置：
  - `robot_config`: 太空机器人配置
  - `astromesh_config`: AstroMesh配置

## 4. 新构建器设计

### 4.1 类名

`IntegratedAstroMeshSystemBuilder`

### 4.2 文件位置

`spacedyn/mujoco/integrated_system_builder.py`（新建）

### 4.3 配置类

```python
@dataclass
class IntegratedSystemConfig:
    """Configuration for integrated space robot + AstroMesh system."""
    
    # Space robot configuration
    robot_config: ModelParameters = None
    
    # AstroMesh configuration
    astromesh_config: AstroMeshConfig = None
    
    # Integration parameters
    attach_to_arm_link: int = -1  # -1 = last link, 0-N = specific link
    hub_offset: Tuple[float, float, float] = (0, 0, 0)  # Offset from arm end
    hub_orientation: Tuple[float, float, float] = (0, 0, 0)  # Euler angles
    
    # Optional: Disable rib joints if using arm-joint control
    disable_rib_joints: bool = False
```

### 4.4 核心架构

```python
class IntegratedAstroMeshSystemBuilder:
    """Builder for integrated space robot + AstroMesh system."""
    
    def __init__(self, config: IntegratedSystemConfig):
        self.config = config
        self.xml_parts = []
        
        # Reuse existing builders (composition pattern)
        self.robot_builder = SolarArrayMuJoCoBuilder(config.robot_config)
        self.astromesh_builder = UmbrellaAstroMeshBuilder(config.astromesh_config)
    
    def build(self) -> mujoco.MjModel:
        """Build integrated MuJoCo model."""
        xml_str = self._build_xml()
        return mujoco.MjModel.from_xml_string(xml_str)
    
    def _build_xml(self) -> str:
        """Build complete XML."""
        # 1. Header
        # 2. Compiler
        # 3. Options
        # 4. Assets (combine both)
        # 5. Worldbody (integrated structure)
        # 6. Collision filtering (combine both)
        return '\n'.join(self.xml_parts)
```

### 4.5 关键方法

#### `_add_world_body()`

```python
def _add_world_body(self):
    """Build integrated worldbody structure."""
    
    # Start worldbody
    self.xml_parts.append('  <worldbody>')
    
    # Add lighting
    self._add_lighting()
    
    # Add base body (from robot)
    self._add_base_body()
    
    # Add solar wings (from robot)
    self._add_solar_wings()
    
    # Add manipulator chain (modified to stop at attachment point)
    self._add_manipulator_chain_until_link(self.config.attach_to_arm_link)
    
    # Add 2 DOF joint connector
    self._add_2dof_connector()
    
    # Add AstroMesh Hub (from astromesh)
    self._add_astromesh_hub()
    
    # Add ribs (from astromesh)
    self._add_umbrella_ribs()
    
    # Add reflector mesh (from astromesh)
    self._add_reflector_mesh()
    
    # Close worldbody
    self.xml_parts.append('  </worldbody>')
```

#### `_add_2dof_connector()`

```python
def _add_2dof_connector(self):
    """Add 2 DOF joint connecting manipulator to AstroMesh Hub (coarse control)."""

    config = self.config.astromesh_config

    # Joint Y body (Pitch)
    self.xml_parts.append('    <body name="connector_2dof_Y" pos="0 0 0">')
    self.xml_parts.append(
        f'      <joint name="connector_2dof_Y" type="hinge" '
        f'axis="0 1 0" range="{config.rib_joint_y_range[0]} {config.rib_joint_y_range[1]}"/>'
    )
    self.xml_parts.append(
        f'      <geom name="connector_2dof_Y_geom" type="sphere" size="0.01" mass="0.01"/>'
    )

    # Joint Z body (Yaw)
    self.xml_parts.append('      <body name="connector_2dof_Z" pos="0 0 0">')
    self.xml_parts.append(
        f'      <joint name="connector_2dof_Z" type="hinge" '
        f'axis="0 0 1" range="{config.rib_joint_z_range[0]} {config.rib_joint_z_range[1]}"/>'
    )
    self.xml_parts.append(
        f'      <geom name="connector_2dof_Z_geom" type="sphere" size="0.01" mass="0.01"/>'
    )

    # Note: AstroMesh Hub will be added as child of this body
```

#### `_add_astromesh_hub()`

```python
def _add_astromesh_hub(self):
    """Add AstroMesh Hub as child of connector joint."""
    
    config = self.config.astromesh_config
    
    # Calculate hub position with offset
    offset = self.config.hub_offset
    
    self.xml_parts.append(f'        <body name="astromesh_hub" pos="{offset[0]} {offset[1]} {offset[2]}">')
    
    # Hub geometry (cylinder)
    self.xml_parts.append(
        f'          <geom name="hub_geom" type="cylinder" size="{config.hub_radius} {config.hub_radius} 0.02" '
        f'mass="{config.hub_mass}" material="hub_mat"/>'
    )
    
    # Note: Ribs will be added as children of hub
```

## 5. 实现步骤

### Phase 1: 基础框架（优先级：高）

1. 创建`IntegratedSystemConfig`数据类
2. 创建`IntegratedAstroMeshSystemBuilder`类框架
3. 实现`_build_xml()`基础结构
4. 测试：生成空的MuJoCo模型

### Phase 2: 机器人集成（优先级：高）

1. 从`SolarArrayMuJoCoBuilder`复制基座、太阳翼、机械臂代码
2. 实现`_add_base_body()`
3. 实现`_add_solar_wings()`
4. 实现`_add_manipulator_chain_until_link()`
5. 测试：验证机器人部分正常工作

### Phase 3: 连接器实现（优先级：中）

1. 实现`_add_2dof_connector()`
2. 添加Y和Z轴铰链
3. 添加质量geom（避免MuJoCo错误）
4. 测试：验证关节可旋转

### Phase 4: AstroMesh集成（优先级：中）

1. 从`UmbrellaAstroMeshBuilder`复制Hub、Ribs、Reflector代码
2. 修改Hub添加方式（作为connector的子body）
3. 实现`_add_astromesh_hub()`
4. 实现`_add_umbrella_ribs()`
5. 实现`_add_reflector_mesh()`
6. 测试：验证AstroMesh正确渲染

### Phase 5: 碰撞处理（优先级：低）

1. 合并两个构建器的碰撞过滤规则
2. 添加机器人与AstroMesh之间的碰撞排除
3. 测试：验证无碰撞错误

### Phase 6: 32号演示集成（优先级：高）

1. 修改`examples/32_full_system_demo.py`
2. 使用新构建器创建统一模型
3. 更新动画逻辑（真正控制2 DOF关节）
4. 测试：完整105秒动画

## 6. 代码复用策略

### 6.1 直接复用（复制方法）

适用于：
- 基座结构（`_add_base_body()`）
- 太阳翼结构（`_add_solar_wing()`）
- Ribs结构（`_add_umbrella_rib()`）

### 6.2 修改复用

适用于：
- 机械臂链（需要在特定位置停止）
- Hub添加（需要改变父body为connector_2dof_Z）
- 反射面（需要修改位置）
- Rib末端2 DOF关节（每个rib的link3 anchor处添加）

### 6.3 合并复用

适用于：
- Assets（materials, meshes）
- 碰撞过滤
- Compiler和Options

## 7. 潜在问题和解决方案

### 7.1 质量分布不平衡

**问题**: 机械臂末端负载AstroMesh后，可能导致不稳定

**解决方案**:
- 调整Hub质量（`hub_mass`）
- 调整关节阻尼（`hinge_damping`）
- 考虑使用`dof_damping`代替`joint_damping`

### 7.2 碰穿问题

**问题**: 太阳翼可能与AstroMesh ribs碰撞

**解决方案**:
- 添加`<exclude>`标签
- 设置机械臂初始姿态避免碰撞
- 使用`contype`和`conaffinity`控制碰撞

### 7.3 坐标系混乱

**问题**: 多个坐标系统可能导致方向错误

**解决方案**:
- 使用`coordinate="global"`进行关节定义
- 明确记录每个body的坐标系
- 添加可视化的坐标系axes

### 7.4 性能问题

**问题**: 模型过大导致仿真变慢

**解决方案**:
- 优化反射面网格分段数
- 碰撞几何使用简化形状
- 调整`timestep`

## 8. 测试计划

### 8.1 单元测试

- [ ] 配置类测试
- [ ] XML生成测试
- [ ] 关节索引测试

### 8.2 集成测试

- [ ] 机器人部分测试
- [ ] AstroMesh部分测试
- [ ] 完整系统测试

### 8.3 功能测试

- [ ] 太阳翼展开动画
- [ ] 机械臂部署动画
- [ ] AstroMesh展开动画
- [ ] 2 DOF关节控制
- [ ] 反射面显示

## 9. 文件结构

```
spacedyn/
├── models/
│   └── integrated_system_config.py  (新建)
├── mujoco/
│   ├── solar_array_builder.py      (已有)
│   ├── umbrella_builder.py         (已有)
│   └── integrated_system_builder.py (新建)
└── utils/
    └── reflector_mesh.py           (已有)

examples/
└── 32_full_system_demo.py          (修改)
```

## 10. 时间估算

| 任务 | 预计时间 | 优先级 |
|------|----------|--------|
| Phase 1: 基础框架 | 2小时 | 高 |
| Phase 2: 机器人集成 | 3小时 | 高 |
| Phase 3: 连接器实现 | 2小时 | 中 |
| Phase 4: AstroMesh集成 | 3小时 | 中 |
| Phase 5: 碰撞处理 | 1小时 | 低 |
| Phase 6: 32号演示集成 | 2小时 | 高 |
| **总计** | **13小时** | - |

## 11. 成功标准

1. ✅ 成功创建包含机器人和AstroMesh的MuJoCo模型
2. ✅ 太阳翼展开正常工作
3. ✅ 机械臂部署正常工作
4. ✅ AstroMesh展开正常工作
5. ✅ 连接器2 DOF关节可以控制整体AstroMesh指向（粗调）
6. ✅ Rib末端2 DOF关节可以控制单个反射面指向（精调）
7. ✅ 反射面正确显示
8. ✅ 32号演示完整运行105秒动画
9. ✅ 无碰撞错误
10. ✅ 无物理不稳定

## 12. 后续优化

- 添加负载感知的关节控制
- 优化渲染性能
- 添加更多可视化元素
- 支持多种AstroMesh配置
- 添加交互式控制界面
