# AstroMesh 迁移执行计划

本文档提供详细的迁移步骤，帮助从现有实现迁移到雨伞式设计。

---

## 迁移前准备

### 1. 备份现有代码

```bash
# 创建备份目录
mkdir -p backup/astromesh_old

# 备份关键文件
cp spacedyn/models/astromesh_config.py backup/astromesh_old/
cp spacedyn/models/astromesh_truss.py backup/astromesh_old/
cp spacedyn/mujoco/astromesh_builder.py backup/astromesh_old/
cp examples/30_astromesh_demo.py backup/astromesh_old/ 2>/dev/null || true
```

### 2. 创建Git分支

```bash
git checkout -b feature/astromesh-umbrella-refactor
```

---

## Phase 0: 清理现有代码（预计 0.5天）

### 步骤1: 标记废弃类和方法

#### 文件：`spacedyn/models/astromesh_config.py`

```python
# 在文件开头添加废弃警告
import warnings

@dataclass
class TrussSegmentConfig:
    """
    [DEPRECATED] Use UmbrellaRibConfig instead.

    旧版环形桁架配置，已被雨伞式设计替代。
    """
    # ... 现有代码保持不变 ...

    def __post_init__(self):
        warnings.warn(
            "TrussSegmentConfig is deprecated, use UmbrellaRibConfig instead",
            DeprecationWarning,
            stacklevel=2
        )
```

#### 文件：`spacedyn/models/astromesh_truss.py`

```python
import warnings

class TrussSegment:
    """
    [DEPRECATED] Use UmbrellaRib instead.

    旧版桁架段，已被雨伞式连杆替代。
    """
    def __init__(self, config: TrussSegmentConfig):
        warnings.warn(
            "TrussSegment is deprecated, use UmbrellaRib instead",
            DeprecationWarning,
            stacklevel=2
        )
        # ... 现有代码保持不变 ...


class AstroMeshTruss:
    """
    [DEPRECATED] Will be removed.

    旧版桁架环，已不需要。
    """
    def __init__(self, segments, radius):
        warnings.warn(
            "AstroMeshTruss is deprecated, will be removed",
            DeprecationWarning,
            stacklevel=2
        )
        # ... 现有代码保持不变 ...
```

### 步骤2: 删除Builder中的旧方法

#### 文件：`spacedyn/mujoco/astromesh_builder.py`

```python
# 找到以下方法并删除（或注释掉）
# - _add_radial_segment()
# - _add_simple_ring()

# 保留以下方法（需要修改）
# - _add_hub_with_truss()  # 重命名为 _add_hub_with_umbrella_ribs()
# - _add_reflector_mesh()   # 修改为静态mesh生成
```

**删除前的备份**：
```python
# 在删除前，先将方法复制到文件末尾作为备份
def _add_radial_segment_OLD(self, index: int, num_segments: int):
    """[DEPRECATED] 旧版radial segment，将被_umbrella_rib替代"""
    # ... 原有代码 ...

def _add_simple_ring_OLD(self, num_segments: int):
    """[DEPRECATED] 旧版ring link，将被删除"""
    # ... 原有代码 ...
```

---

## Phase 1: 实现新配置类（预计 0.5天）

### 步骤1: 添加 UmbrellaRibConfig

#### 文件：`spacedyn/models/astromesh_config.py`

```python
# 在文件末尾添加

@dataclass
class UmbrellaRibConfig:
    """Configuration for a single umbrella-style rib.

    An umbrella rib consists of 3 hinge-connected links that deploy
    radially from the hub. The final link has a locking mechanism.

    Attributes:
        link1_length: Length of first (proximal) link [m]
        link2_length: Length of second (middle) link [m]
        link3_length: Length of third (distal) link [m]

        hinge1_angle_range: Angle range for first hinge [rad]
        hinge2_angle_range: Angle range for second hinge [rad]

        lock_joint_type: Locking mechanism type ('high_damping' or 'position')
        lock_joint_damping: Damping value for high-damping lock [N·m·s/rad]
        lock_joint_target_angle: Target angle for position-controlled lock [rad]

        link_radius: Radius/width of link cross-section [m]
        link_mass: Mass of each link [kg]
    """
    # Link dimensions
    link1_length: float = 0.25
    link2_length: float = 0.25
    link3_length: float = 0.25

    # Hinge parameters
    hinge1_angle_range: Tuple[float, float] = (0.0, 2.5)  # [0°, 143°]
    hinge2_angle_range: Tuple[float, float] = (0.0, 2.5)  # [0°, 143°]

    # Locking mechanism
    lock_joint_type: str = "high_damping"
    lock_joint_damping: float = 500.0
    lock_joint_target_angle: float = 2.5

    # Link properties
    link_radius: float = 0.015  # 1.5cm
    link_mass: float = 0.1  # [kg] per link

    def __post_init__(self):
        """Validate configuration."""
        if self.link1_length <= 0 or self.link2_length <= 0 or self.link3_length <= 0:
            raise ValueError("Link lengths must be positive")

        if self.lock_joint_type not in ["high_damping", "position"]:
            raise ValueError("lock_joint_type must be 'high_damping' or 'position'")

        if self.hinge1_angle_range[0] >= self.hinge1_angle_range[1]:
            raise ValueError("hinge1_angle_range must be (min_angle, max_angle) with min < max")

        if self.hinge2_angle_range[0] >= self.hinge2_angle_range[1]:
            raise ValueError("hinge2_angle_range must be (min_angle, max_angle) with min < max")
```

### 步骤2: 更新 AstroMeshConfig

```python
@dataclass
class AstroMeshConfig:
    """Configuration for AstroMesh reflector antenna (umbrella-style)."""
    # ... 现有字段 ...

    # Umbrella-style ribs (NEW)
    ribs_count: int = 6  # Number of umbrella ribs
    rib_config: Optional[UmbrellaRibConfig] = None  # Rib configuration

    def __post_init__(self):
        """Calculate derived parameters."""
        # ... 现有代码 ...

        # Initialize rib_config if not provided
        if self.rib_config is None:
            self.rib_config = UmbrellaRibConfig(
                link1_length=self.truss_radius / 3,
                link2_length=self.truss_radius / 3,
                link3_length=self.truss_radius / 3,
            )
```

---

## Phase 2: 实现新模型类（预计 1天）

### 步骤: 创建 UmbrellaRib 类

#### 新文件：`spacedyn/models/umbrella_rib.py`

```python
"""Umbrella-style rib model for AstroMesh."""

import numpy as np
from typing import Tuple
from dataclasses import dataclass

from .astromesh_config import UmbrellaRibConfig


class UmbrellaRib:
    """Represents a single umbrella-style rib with 3 hinge-connected links.

    Structure:
        Hub -> [hinge1] -> Link1 -> [hinge2] -> Link2 -> [lock] -> Link3 -> Anchor
    """

    def __init__(self, config: UmbrellaRibConfig, index: int):
        """Initialize umbrella rib.

        Args:
            config: UmbrellaRibConfig instance
            index: Rib index (0 to n-1)
        """
        self.config = config
        self.index = index

        # Link lengths
        self.link1_length = config.link1_length
        self.link2_length = config.link2_length
        self.link3_length = config.link3_length

        # Joint states
        self.hinge1_angle = config.hinge1_angle_range[0]
        self.hinge2_angle = config.hinge2_angle_range[0]
        self.lock_angle = 0.0  # Initial unlocked position

    def get_hinge_angles(self) -> Tuple[float, float]:
        """Get current hinge angles.

        Returns:
            Tuple of (hinge1_angle, hinge2_angle) in radians
        """
        return self.hinge1_angle, self.hinge2_angle

    def set_hinge_angles(self, angle1: float, angle2: float):
        """Set hinge angles.

        Args:
            angle1: Angle for hinge 1 [rad]
            angle2: Angle for hinge 2 [rad]
        """
        min1, max1 = self.config.hinge1_angle_range
        min2, max2 = self.config.hinge2_angle_range

        self.hinge1_angle = np.clip(angle1, min1, max1)
        self.hinge2_angle = np.clip(angle2, min2, max2)

    def get_deployment_ratio(self) -> float:
        """Get deployment ratio (0 = stowed, 1 = fully deployed).

        Returns:
            Deployment ratio [0, 1]
        """
        min_angle, max_angle = self.config.hinge1_angle_range
        current_angle = self.hinge1_angle
        ratio = (current_angle - min_angle) / (max_angle - min_angle)
        return np.clip(ratio, 0.0, 1.0)

    def is_fully_deployed(self, tolerance: float = 0.01) -> bool:
        """Check if rib is fully deployed.

        Args:
            tolerance: Angle tolerance [rad]

        Returns:
            True if fully deployed
        """
        _, max_angle = self.config.hinge1_angle_range
        return abs(self.hinge1_angle - max_angle) < tolerance

    def get_anchor_position(self, angle_offset: float) -> Tuple[float, float, float]:
        """Calculate anchor point position in world coordinates.

        Args:
            angle_offset: Angular offset of this rib [rad]

        Returns:
            Tuple of (x, y, z) anchor position
        """
        # Forward kinematics for 3-link chain
        theta1 = self.hinge1_angle
        theta2 = self.hinge2_angle

        # Link positions in local frame (2D simplification)
        x1 = self.link1_length * np.cos(theta1)
        y1 = self.link1_length * np.sin(theta1)

        x2 = x1 + self.link2_length * np.cos(theta1 + theta2)
        y2 = y1 + self.link2_length * np.sin(theta1 + theta2)

        # Anchor point (end of link3, assumes lock_joint keeps link3 straight)
        x3 = x2 + self.link3_length * np.cos(theta1 + theta2)
        y3 = y2 + self.link3_length * np.sin(theta1 + theta2)

        # Rotate to world frame (around Z axis)
        x_world = x3 * np.cos(angle_offset) - y3 * np.sin(angle_offset)
        y_world = x3 * np.sin(angle_offset) + y3 * np.cos(angle_offset)
        z_world = 0.0  # Planar deployment

        return (x_world, y_world, z_world)

    def __repr__(self) -> str:
        """String representation."""
        return (f"UmbrellaRib(index={self.index}, "
                f"hinge1={self.hinge1_angle:.2f} rad, "
                f"hinge2={self.hinge2_angle:.2f} rad, "
                f"deployment={self.get_deployment_ratio():.2%})")
```

---

## Phase 3: 重写Builder（预计 1天）

### 步骤1: 重写 _add_hub_with_truss()

#### 文件：`spacedyn/mujoco/astromesh_builder.py`

```python
def _add_hub_with_truss(self):
    """Add central hub with umbrella-style ribs.

    Creates 6 umbrella ribs, each with 3 hinge-connected links.
    """
    num_ribs = self.config.ribs_count
    if num_ribs < 3:
        raise ValueError(f"Must have at least 3 ribs, got {num_ribs}")

    # Start hub body
    self.xml_parts.append('    <body name="hub" pos="0 0 0">')

    # Hub geom
    self.xml_parts.append(f'      <geom name="hub_geom" type="cylinder" '
                         f'size="{self.config.hub_radius} {self.config.hub_radius * 0.5}" '
                         f'material="hub_material" mass="{self.config.hub_mass}"/>')

    # Hub freejoint
    self.xml_parts.append('      <freejoint name="hub_freejoint"/>')

    # Add each umbrella rib
    for i in range(num_ribs):
        self._add_umbrella_rib(i, num_ribs)

    # Close hub body
    self.xml_parts.append('    </body>')
```

### 步骤2: 实现 _add_umbrella_rib()

```python
def _add_umbrella_rib(self, rib_index: int, total_ribs: int):
    """Add a single umbrella rib with 3 hinge-connected links.

    Each rib extends from the hub and consists of:
        Link1 --[hinge1]--> Link2 --[hinge2]--> Link3 --[lock]--> Anchor

    Args:
        rib_index: Rib index (0 to n-1)
        total_ribs: Total number of ribs
    """
    rib_config = self.config.rib_config
    angle_offset = (2 * np.pi * rib_index) / total_ribs

    rib_name = f"rib_{rib_index}"

    # === Link1 (proximal, connected to hub) ===
    self.xml_parts.append(f'      <body name="{rib_name}_link1" pos="0 0 0">')

    # Hinge1: rotates about Y axis in local frame
    min_angle, max_angle = rib_config.hinge1_angle_range
    self.xml_parts.append(f'        <joint name="{rib_name}_hinge1" type="hinge" axis="0 1 0" '
                         f'range="{min_angle:.4f} {max_angle:.4f}" '
                         f'stiffness="10.0" damping="20.0"/>')

    # Link1 geom: box along X axis
    l1_half = rib_config.link1_length / 2
    l1_radius = rib_config.link_radius
    self.xml_parts.append(f'        <geom name="{rib_name}_link1_geom" type="box" '
                         f'pos="{l1_half:.4f} 0 0" '
                         f'size="{l1_half:.4f} {l1_radius:.4f} {l1_radius:.4f}" '
                         f'material="truss_material" mass="{rib_config.link_mass:.4f}"/>')

    # === Link2 (middle) ===
    self.xml_parts.append(f'        <body name="{rib_name}_link2" pos="{rib_config.link1_length:.4f} 0 0">')

    # Hinge2: rotates about Y axis
    min_angle, max_angle = rib_config.hinge2_angle_range
    self.xml_parts.append(f'          <joint name="{rib_name}_hinge2" type="hinge" axis="0 1 0" '
                         f'range="{min_angle:.4f} {max_angle:.4f}" '
                         f'stiffness="10.0" damping="20.0"/>')

    # Link2 geom
    l2_half = rib_config.link2_length / 2
    self.xml_parts.append(f'          <geom name="{rib_name}_link2_geom" type="box" '
                         f'pos="{l2_half:.4f} 0 0" '
                         f'size="{l2_half:.4f} {l1_radius:.4f} {l1_radius:.4f}" '
                         f'material="truss_material" mass="{rib_config.link_mass:.4f}"/>')

    # === Link3 (distal, with locking joint) ===
    self.xml_parts.append(f'          <body name="{rib_name}_link3" pos="{rib_config.link2_length:.4f} 0 0">')

    # Lock joint
    if rib_config.lock_joint_type == "high_damping":
        self.xml_parts.append(f'            <joint name="{rib_name}_lock_joint" type="hinge" axis="0 1 0" '
                             f'range="0.0 {rib_config.lock_joint_target_angle:.4f}" '
                             f'stiffness="10.0" damping="{rib_config.lock_joint_damping:.4f}"/>')
    else:  # position control
        self.xml_parts.append(f'            <joint name="{rib_name}_lock_joint" type="hinge" axis="0 1 0" '
                             f'range="0.0 {rib_config.lock_joint_target_angle:.4f}" '
                             f'stiffness="100.0" damping="10.0"/>')

    # Link3 geom
    l3_half = rib_config.link3_length / 2
    self.xml_parts.append(f'            <geom name="{rib_name}_link3_geom" type="box" '
                         f'pos="{l3_half:.4f} 0 0" '
                         f'size="{l3_half:.4f} {l1_radius:.4f} {l1_radius:.4f}" '
                         f'material="truss_material" mass="{rib_config.link_mass:.4f}"/>')

    # Anchor point (sphere geom at the end)
    anchor_radius = 0.02
    self.xml_parts.append(f'            <geom name="{rib_name}_anchor" type="sphere" '
                         f'pos="{rib_config.link3_length:.4f} 0 0" '
                         f'size="{anchor_radius:.4f}" '
                         f'material="hub_material" mass="0.01"/>')

    # Close all bodies
    self.xml_parts.append(f'          </body>')  # link3
    self.xml_parts.append(f'        </body>')  # link2
    self.xml_parts.append(f'      </body>')  # link1
```

### 步骤3: 添加碰撞过滤

```python
def _add_compiler(self):
    """Add compiler settings with collision filtering."""
    self.xml_parts.append('  <compiler angle="radian" coordinate="local">')

    # Exclude collisions between ribs to prevent self-collision
    num_ribs = self.config.ribs_count
    for i in range(num_ribs):
        for j in range(i + 1, num_ribs):
            self.xml_parts.append(
                f'    <exclude body="rib_{i}_link1" body="rib_{j}_link1"/>'
            )
            self.xml_parts.append(
                f'    <exclude body="rib_{i}_link1" body="rib_{j}_link2"/>'
            )
            self.xml_parts.append(
                f'    <exclude body="rib_{i}_link1" body="rib_{j}_link3"/>'
            )
            self.xml_parts.append(
                f'    <exclude body="rib_{i}_link2" body="rib_{j}_link1"/>'
            )
            self.xml_parts.append(
                f'    <exclude body="rib_{i}_link2" body="rib_{j}_link2"/>'
            )
            self.xml_parts.append(
                f'    <exclude body="rib_{i}_link2" body="rib_{j}_link3"/>'
            )
            self.xml_parts.append(
                f'    <exclude body="rib_{i}_link3" body="rib_{j}_link1"/>'
            )
            self.xml_parts.append(
                f'    <exclude body="rib_{i}_link3" body="rib_{j}_link2"/>'
            )
            self.xml_parts.append(
                f'    <exclude body="rib_{i}_link3" body="rib_{j}_link3"/>'
            )

    self.xml_parts.append('  </compiler>')
```

---

## Phase 4: 反射面模块（预计 2天）

### 步骤: 创建 reflector_mesh.py

按照 `docs/reflector_mesh_design.md` 中的设计实现：
- `ParaboloidFitter` 类
- `MeshGenerator` 类
- `ReflectorMesh` 类

（参考该文档的完整代码）

---

## Phase 5: 验证与测试（预计 1天）

### 步骤1: 创建简单测试

```python
# test_umbrella_rib.py
import numpy as np
from spacedyn.models.umbrella_rib import UmbrellaRib
from spacedyn.models.astromesh_config import UmbrellaRibConfig

def test_umbrella_rib():
    config = UmbrellaRibConfig()
    rib = UmbrellaRib(config, index=0)

    # Test stowed state
    assert rib.get_deployment_ratio() == 0.0
    assert not rib.is_fully_deployed()

    # Test deployment
    rib.set_hinge_angles(1.25, 1.25)
    assert rib.get_deployment_ratio() == 0.5

    # Test fully deployed
    rib.set_hinge_angles(2.5, 2.5)
    assert rib.is_fully_deployed()
    assert rib.get_deployment_ratio() == 1.0

    print("All tests passed!")

if __name__ == "__main__":
    test_umbrella_rib()
```

### 步骤2: 创建简单演示

```python
# examples/30_umbrella_simple.py
from spacedyn.models.astromesh_config import AstroMeshConfig, UmbrellaRibConfig
from spacedyn.mujoco.astromesh_builder import create_astromesh_model
import mujoco

def main():
    # Create config
    rib_config = UmbrellaRibConfig(
        link1_length=0.25,
        link2_length=0.25,
        link3_length=0.25,
    )

    config = AstroMeshConfig(
        reflector_major_axis=1.2,
        reflector_minor_axis=0.6,
        ribs_count=6,
        rib_config=rib_config,
    )

    # Build model
    model = create_astromesh_model(config)
    print(f"Model has {model.nq} DOFs")

    # ... simulate ...

if __name__ == "__main__":
    main()
```

---

## 回滚计划

如果迁移出现问题，可以快速回滚：

```bash
# 回滚到迁移前
git checkout master

# 或者恢复备份
cp backup/astromesh_old/astromesh_config.py spacedyn/models/
cp backup/astromesh_old/astromesh_truss.py spacedyn/models/
cp backup/astromesh_old/astromesh_builder.py spacedyn/mujoco/
```

---

**迁移计划版本**: v1.0
**创建日期**: 2026-02-19
