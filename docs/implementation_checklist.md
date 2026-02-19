# AstroMesh 简化版实现检查清单

## Phase 1: 雨伞式桁架基础

### 1.1 更新配置类

#### 文件：`spacedyn/models/astromesh_config.py`

- [ ] 添加 `UmbrellaRibConfig` 数据类
  ```python
  @dataclass
  class UmbrellaRibConfig:
      link1_length: float = 0.25
      link2_length: float = 0.25
      link3_length: float = 0.25
      hinge1_angle_range: Tuple[float, float] = (0.0, 2.5)
      hinge2_angle_range: Tuple[float, float] = (0.0, 2.5)
      lock_joint_type: str = "high_damping"
      lock_joint_damping: float = 500.0
  ```

- [ ] 在 `AstroMeshConfig` 中添加
  - `rib_config: UmbrellaRibConfig = None`
  - `ribs_count: int = 6`

### 1.2 创建连杆模型

#### 文件：`spacedyn/models/astromesh_truss.py`

- [ ] 添加 `UmbrellaRib` 类
  - [ ] `__init__(self, config: UmbrellaRibConfig, index: int)`
  - [ ] `get_link_lengths() -> Tuple[float, float, float]`
  - [ ] `get_hinge_config(hinge_index: int) -> Dict`
  - [ ] `get_lock_joint_config() -> Dict`

### 1.3 MuJoCo 构建

#### 文件：`spacedyn/mujoco/astromesh_builder.py`

- [ ] 重构 `_add_hub_with_truss()`
  - [ ] Hub body 创建
  - [ ] 循环添加6个连杆

- [ ] 实现 `_add_umbrella_rib(rib_index: int, total_ribs: int)`
  - [ ] 计算角度偏移：`angle_offset = rib_index * (2π / total_ribs)`
  - [ ] 创建 `rib_0_body` 作为hub的子body
  - [ ] 添加 `rib_0_hinge1` joint（绕Y轴）
  - [ ] 添加 `rib_0_link1` geom
  - [ ] 创建 `rib_0_link2` body（link1的子body）
  - [ ] 添加 `rib_0_hinge2` joint
  - [ ] 添加 `rib_0_link2` geom
  - [ ] 创建 `rib_0_link3` body（link2的子body）
  - [ ] 添加 `rib_0_lock_joint`（高阻尼）
  - [ ] 添加 `rib_0_link3` geom
  - [ ] 添加 `rib_0_anchor` geom（sphere，标记锚点）

- [ ] 删除或注释掉旧的 `_add_radial_segment()`
- [ ] 删除或注释掉 `_add_simple_ring()`

### 1.4 展开测试

#### 文件：`examples/30_umbrella_demo.py`（新建）

- [ ] 导入必要的模块
- [ ] 创建 `AstroMeshConfig` 和 `UmbrellaRibConfig`
- [ ] 构建MuJoCo模型
- [ ] 创建simulator和viewer
- [ ] 定义展开轨迹
  - [ ] hinge1: 0 → 2.5 rad (5s)
  - [ ] hinge2: 0 → 2.5 rad (5s)
- [ ] 动画循环
- [ ] 验证锁止机制（检查末端关节是否稳定）

---

## Phase 2: 反射面绘制

### 2.1 曲面拟合算法

#### 文件：`spacedyn/utils/reflector_mesh.py`（新建）

- [ ] 实现 `ParaboloidFitter` 类
  - [ ] `__init__(self, full_model=False)`
  - [ ] `fit(self, anchor_positions) -> np.ndarray`
  - [ ] `evaluate(self, x, y) -> float`
  - [ ] `generate_surface(self, x_range, y_range, nx, ny) -> (X, Y, Z)`
  - [ ] `get_error_metrics(self) -> dict`

### 2.2 反射面Mesh生成

#### 文件：`spacedyn/utils/reflector_mesh.py`

- [ ] 实现 `MeshGenerator` 类
  - [ ] `__init__(self, major_axis, minor_axis, grid_resolution)`
  - [ ] `generate_from_anchors(self, anchor_positions, method) -> (vertices, faces)`
  - [ ] `_generate_paraboloid_mesh(self, anchor_positions) -> (vertices, faces)`
  - [ ] `save_to_obj(self, vertices, faces, filepath)`

### 2.3 反射面渲染

#### 文件：`spacedyn/mujoco/astromesh_builder.py`

- [ ] 在 `_add_assets()` 中添加反射面mesh asset
  - [ ] 调用 `reflector_mesh.update_from_anchors(anchor_positions)`
  - [ ] 调用 `reflector_mesh.get_mujoco_mesh_xml()`
  - [ ] 插入XML

- [ ] 在 `_add_world_body()` 中添加反射面geom body
  - [ ] 创建 `reflector_mesh_body`
  - [ ] 添加 `reflector_mesh_geom`（使用mesh asset）
  - [ ] 设置半透明材质

#### 文件：`spacedyn/mujoco/animation.py`

- [ ] 添加反射面可视化增强（可选）
  - [ ] 自定义渲染回调
  - [ ] 绘制锚点位置

### 2.4 锚点位置查询

#### 文件：`spacedyn/mujoco/astromesh_builder.py`

- [ ] 实现 `_get_anchor_positions(self, model, data) -> List[Tuple[float, float, float]]`
  - [ ] 遍历6个锚点body
  - [ ] 获取世界坐标：`data.xpos[body_id]`
  - [ ] 返回坐标列表

#### 文件：`examples/30_astromesh_demo.py`

- [ ] 在展开完成后查询锚点位置
- [ ] 打印锚点坐标
- [ ] 验证锚点分布是否接近椭圆

---

## Phase 3: 3 DOF 末端关节

### 3.1 3 DOF 关节建模

#### 文件：`spacedyn/mujoco/astromesh_builder.py`

- [ ] 修改Hub结构
  - [ ] 将Hub改为worldbody的子body（通过3 DOF关节）
  - [ ] 或：创建3 DOF关节body作为Hub的父body

- [ ] 添加3 DOF关节
  - [ ] `astromesh_joint_roll`（绕X轴）
  - [ ] `astromesh_joint_pitch`（绕Y轴）
  - [ ] `astromesh_joint_yaw`（绕Z轴）

- [ ] 关节参数
  - [ ] `range`: `(-np.pi, np.pi)` 或根据需要设置
  - [ ] `stiffness`: `10.0`
  - [ ] `damping`: `50.0`

### 3.2 关节控制

#### 文件：`examples/30_astromesh_demo.py`

- [ ] 添加3 DOF关节控制
  - [ ] `joint_roll`: 0 → 0.5 rad
  - [ ] `joint_pitch`: 0 → 0.3 rad
  - [ ] `joint_yaw`: 0 → 0.2 rad
- [ ] 验证关节运动

---

## Phase 4: 集成与测试

### 4.1 独立AstroMesh演示

#### 文件：`examples/30_astromesh_demo.py`

- [ ] 完善展开动画阶段
  - [ ] Phase 1: 初始化 (2s)
  - [ ] Phase 2: hinge1展开 (5s)
  - [ ] Phase 3: hinge2展开 (5s)
  - [ ] Phase 4: 稳定/锁止 (3s)
  - [ ] Phase 5: 3 DOF关节指向 (5s)
  - [ ] Phase 6: 最终稳定 (2s)

- [ ] 添加文本标注
- [ ] 添加关节角度显示
- [ ] 添加视角切换

### 4.2 机械臂集成

#### 文件：`examples/31_astromesh_robot_demo.py`（从29复制）

- [ ] 复制 `examples/29_3d_animation_demo.py`
- [ ] 在机械臂末端添加AstroMesh
  - [ ] 修改 `create_space_robot_with_solar_wings()` 添加参数 `has_astromesh=True`
  - [ ] 在末端body添加3 DOF关节 + Hub + 连杆

- [ ] 扩展动画阶段
  - [ ] Phase 1-6: 保持原有（太阳能板 + 机械臂）
  - [ ] Phase 7: 连杆展开 (10s)
  - [ ] Phase 8: 反射面显示 (3s)
  - [ ] Phase 9: 3 DOF指向 (5s)
  - [ ] Phase 10: 最终稳定 (5s)

### 4.3 碰撞检测

#### 文件：`spacedyn/mujoco/astromesh_builder.py`

- [ ] 在 `<compiler>` 中添加碰撞过滤
  ```xml
  <compiler angle="radian" coordinate="local">
    <exclude body="rib_0" body="rib_1"/>
    <exclude body="rib_0" body="rib_2"/>
    <!-- ... 排除所有rib之间的碰撞 ... -->
  </compiler>
  ```

- [ ] 测试碰撞
  - [ ] 验证连杆间无碰撞
  - [ ] 验证连杆与机械臂/太阳能板的碰撞检测

### 4.4 性能优化

#### 文件：`examples/30_astromesh_demo.py` / `examples/31_astromesh_robot_demo.py`

- [ ] 调整关节阻尼参数
- [ ] 优化展开轨迹（使用平滑函数）
- [ ] 调整反射面网格密度
- [ ] 测试帧率（目标 ≥30 FPS）

---

## Phase 5: 文档与示例

### 5.1 API文档

- [ ] 更新 `docs/astromesh_api.md`
  - [ ] `UmbrellaRibConfig` 参数说明
  - [ ] `AstroMeshConfig` 新增参数说明
  - [ ] `UmbrellaRib` 类文档

- [ ] 更新 `docs/reflector_mesh_design.md`
  - [ ] 补充实际使用示例
  - [ ] 添加性能优化建议

### 5.2 使用示例

- [ ] 创建 `examples/quickstart_astromesh.py`
  - [ ] 最小可运行示例
  - [ ] 参数修改示例

### 5.3 视频演示

- [ ] 录制 `examples/30_astromesh_demo.py` 动画
- [ ] 录制 `examples/31_astromesh_robot_demo.py` 动画
- [ ] 添加截图到文档

---

## 测试检查清单

### 单元测试

#### 文件：`tests/test_umbrella_rib.py`（新建）

- [ ] 测试 `UmbrellaRibConfig` 参数
- [ ] 测试 `UmbrellaRib` 类方法
- [ ] 测试角度计算

#### 文件：`tests/test_reflector_mesh.py`（新建）

- [ ] 测试 `ParaboloidFitter`
  - [ ] 测试拟合精度
  - [ ] 测试误差计算

- [ ] 测试 `MeshGenerator`
  - [ ] 测试网格生成
  - [ ] 测试OBJ导出

- [ ] 测试 `ReflectorMesh`
  - [ ] 测试完整流程

### 集成测试

#### 文件：`tests/test_astromesh_integration.py`（新建）

- [ ] 测试完整模型构建
- [ ] 测试展开轨迹
- [ ] 测试锚点位置

---

## 代码质量检查

### 代码风格

- [ ] 所有文件符合PEP 8
- [ ] 类型注解完整
- [ ] 文档字符串完整

### 错误处理

- [ ] 参数验证
- [ ] 边界条件处理
- [ ] 清晰的错误消息

### 性能

- [ ] 无内存泄漏
- [ ] 帧率 ≥30 FPS
- [ ] 初始化时间 <5s

---

## 发布前检查

### 功能完整性

- [ ] 所有Phase任务完成
- [ ] 所有示例可运行
- [ ] 所有测试通过

### 文档完整性

- [ ] API文档完整
- [ ] 用户指南完整
- [ ] 示例代码清晰

### 版本控制

- [ ] Git commit消息清晰
- [ ] 版本号更新
- [ ] CHANGELOG更新

---

**检查清单版本**: v1.0
**创建日期**: 2026-02-19
