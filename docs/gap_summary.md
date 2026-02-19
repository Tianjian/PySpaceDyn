# AstroMesh 现有实现 vs 新设计 - 快速参考

## 一览表

| 方面 | 现有实现 | 新设计 | 动作 |
|------|----------|--------|------|
| **配置类** | `TrussSegmentConfig` | `UmbrellaRibConfig` | 新增 |
| **模型类** | `TrussSegment`, `AstroMeshTruss` | `UmbrellaRib` | 新增，旧废弃 |
| **桁架结构** | Hub + 6个radial_segment + 6个ring_link | Hub + 6个3段铰链连杆 | 重写 |
| **层级关系** | segment直连hub，ring_link独立 | link1→link2→link3（层级） | 重写 |
| **锁止机制** | 无 | lock_joint（高阻尼） | 新增 |
| **反射面** | 物理仿真（未完成） | 视觉绘制（静态） | 新模块 |
| **碰撞过滤** | 无 | rib间无碰撞 | 新增 |

---

## 代码变更清单

### 需要新增的文件

```
spacedyn/models/umbrella_rib.py          [NEW] UmbrellaRib 类
spacedyn/utils/reflector_mesh.py          [NEW] 反射面生成模块
examples/30_umbrella_simple.py           [NEW] 简单演示
tests/test_umbrella_rib.py               [NEW] 单元测试
tests/test_reflector_mesh.py              [NEW] 反射面测试
```

### 需要修改的文件

```
spacedyn/models/astromesh_config.py       [MOD] 添加 UmbrellaRibConfig
spacedyn/mujoco/astromesh_builder.py     [MOD] 重写 _add_hub_with_truss 等
```

### 需要废弃/删除的类

```
spacedyn/models/astromesh_truss.py
    └── TrussSegment                    [DEPRECATED] 替代为 UmbrellaRib
    └── AstroMeshTruss                   [DEPRECATED] 不再需要

spacedyn/models/astromesh_config.py
    └── TrussSegmentConfig               [DEPRECATED] 替代为 UmbrellaRibConfig

spacedyn/mujoco/astromesh_builder.py
    └── _add_radial_segment()            [DEPRECATED] 替代为 _add_umbrella_rib()
    └── _add_simple_ring()               [DELETED] 不再需要
```

---

## 方法映射表

### Builder类方法变化

| 旧方法 | 新方法 | 变化 |
|--------|--------|------|
| `TrussSegment` | `UmbrellaRib` | 完全不同的模型 |
| `_add_hub_with_truss()` | `_add_hub_with_umbrella_ribs()` | 实现逻辑改变 |
| `_add_radial_segment()` | `_add_umbrella_rib()` | 单段→3段铰链 |
| `_add_simple_ring()` | (删除) | 不再需要视觉环 |
| `_add_reflector_mesh()` | `_add_reflector_mesh()` | 改为静态mesh |

### 配置类字段变化

| 旧字段 | 新字段 | 变化 |
|--------|--------|------|
| `truss_segment_length` | `rib_config.link1/2/3_length` | 单长度→三段长度 |
| `hinge_angle_range` | `rib_config.hinge1/2_angle_range` | 单范围→两个范围 |
| (无) | `rib_config.lock_joint_damping` | 新增锁止参数 |
| `mesh_stiffness` | (删除) | 不物理仿真 |

---

## 迁移时间估算

| Phase | 任务 | 预计时间 | 依赖 |
|-------|------|----------|------|
| 0 | 清理与备份 | 0.5天 | - |
| 1 | 配置类 | 0.5天 | Phase 0 |
| 2 | 模型类 | 1天 | Phase 1 |
| 3 | Builder | 1天 | Phase 2 |
| 4 | 反射面 | 2天 | Phase 3 |
| 5 | 测试验证 | 1天 | Phase 4 |
| **总计** | | **6天** | |

---

## 风险矩阵

| 风险 | 概率 | 影响 | 缓解 |
|------|------|------|------|
| 新设计仍有缺陷 | 中 | 高 | 先做最小原型验证 |
| 迁移破坏现有功能 | 低 | 高 | 完整备份+Git分支 |
| 时间超期 | 中 | 中 | 分阶段交付 |
| 性能问题 | 低 | 中 | 性能测试+优化 |

---

## 关键决策点

### 决策1: 采用完全重写还是渐进式迁移？

**推荐：完全重写**

理由：
- 新设计与旧设计理念完全不同
- 保留旧代码增加维护负担
- 完全重写代码更清晰

### 决策2: 反射面何时生成？

**推荐：静态预生成**

理由：
- MuJoCo不支持运行时修改mesh
- 展开形状相对固定
- 性能更好

### 决策3: 锁止机制类型？

**推荐：高阻尼**

理由：
- 实现简单，无需actuator
- 效果稳定
- 参数可调

---

## 验收标准

### Phase 1: 配置类

- [ ] `UmbrellaRibConfig` 类定义正确
- [ ] 参数验证正常工作
- [ ] 文档字符串完整

### Phase 2: 模型类

- [ ] `UmbrellaRib` 类创建成功
- [ ] `get_anchor_position()` 计算正确
- [ ] 单元测试全部通过

### Phase 3: Builder

- [ ] 模型编译成功
- [ ] 6个连杆正确生成
- [ ] 碰撞过滤有效

### Phase 4: 反射面

- [ ] 反射面网格生成成功
- [ ] 拟合误差 < 1mm
- [ ] MuJoCo渲染正常

### Phase 5: 集成

- [ ] 展开动画流畅
- [ ] 帧率 ≥ 30 FPS
- [ ] 无碰撞问题

---

**快速参考版本**: v1.0
**创建日期**: 2026-02-19
