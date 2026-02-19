# AstroMesh 反射面网格生成器设计文档

## 概述

本文档描述 AstroMesh 反射面网格生成的详细设计，包括曲面拟合算法、网格生成方法和MuJoCo集成。

---

## 模块架构

```
spacedyn/utils/reflector_mesh.py
├── ParaboloidFitter       # 椭圆抛物面拟合器
├── MeshGenerator          # 网格生成器
└── ReflectorMesh          # 反射面网格类
```

---

## 1. 椭圆抛物面拟合器 (ParaboloidFitter)

### 数学模型

椭圆抛物面方程：
$$z = z_0 + a x^2 + b y^2 + c xy + d x + e y$$

展开到二次项（无交叉项简化版）：
$$z = z_0 + a x^2 + b y^2$$

### API设计

```python
import numpy as np
from scipy.optimize import least_squares

class ParaboloidFitter:
    """椭圆抛物面拟合器"""

    def __init__(self, full_model=False):
        """初始化拟合器

        Args:
            full_model: 是否使用完整模型（含交叉项和线性项）
        """
        self.full_model = full_model
        self.params = None  # 拟合参数 (z0, a, b, c, d, e)
        self.residuals = None  # 拟合残差

    def fit(self, anchor_positions):
        """拟合椭圆抛物面

        Args:
            anchor_positions: 锚点坐标列表 [(x1, y1, z1), ...]

        Returns:
            拟合参数 (z0, a, b, c, d, e)
        """
        X = np.array([(x, y) for x, y, z in anchor_positions])
        Z = np.array([z for x, y, z in anchor_positions])

        if self.full_model:
            # 完整模型: z = z0 + a*x² + b*y² + c*xy + d*x + e*y
            A = np.column_stack([
                np.ones(len(X)),
                X[:, 0]**2,
                X[:, 1]**2,
                X[:, 0] * X[:, 1],
                X[:, 0],
                X[:, 1]
            ])
        else:
            # 简化模型: z = z0 + a*x² + b*y²
            A = np.column_stack([
                np.ones(len(X)),
                X[:, 0]**2,
                X[:, 1]**2
            ])

        # 最小二乘拟合
        self.params, _, _, _ = np.linalg.lstsq(A, Z, rcond=None)
        self.residuals = Z - A @ self.params

        return self.params

    def evaluate(self, x, y):
        """评估拟合曲面在点(x,y)的z值

        Args:
            x, y: 坐标（可以是标量或数组）

        Returns:
            z值
        """
        if self.params is None:
            raise ValueError("未进行拟合，请先调用fit()")

        if self.full_model:
            z0, a, b, c, d, e = self.params
            return z0 + a*x**2 + b*y**2 + c*x*y + d*x + e*y
        else:
            z0, a, b = self.params
            return z0 + a*x**2 + b*y**2

    def generate_surface(self, x_range, y_range, nx=50, ny=50):
        """生成曲面网格

        Args:
            x_range: x范围 (x_min, x_max)
            y_range: y范围 (y_min, y_max)
            nx, ny: 网格分辨率

        Returns:
            X, Y, Z: 网格坐标矩阵
        """
        x = np.linspace(x_range[0], x_range[1], nx)
        y = np.linspace(y_range[0], y_range[1], ny)
        X, Y = np.meshgrid(x, y)
        Z = self.evaluate(X, Y)
        return X, Y, Z

    def get_error_metrics(self):
        """获取拟合误差指标

        Returns:
            dict: 包含rmse, max_error, mean_error等指标
        """
        if self.residuals is None:
            return None

        return {
            'rmse': np.sqrt(np.mean(self.residuals**2)),
            'max_error': np.max(np.abs(self.residuals)),
            'mean_error': np.mean(np.abs(self.residuals)),
            'std_error': np.std(self.residuals)
        }
```

### 使用示例

```python
from spacedyn.utils.reflector_mesh import ParaboloidFitter

# 6个锚点位置
anchor_positions = [
    (0.6, 0.0, 0.15),
    (0.3, 0.52, 0.12),
    (-0.3, 0.52, 0.12),
    (-0.6, 0.0, 0.15),
    (-0.3, -0.52, 0.12),
    (0.3, -0.52, 0.12),
]

# 拟合
fitter = ParaboloidFitter(full_model=False)
params = fitter.fit(anchor_positions)

# 评估
error = fitter.get_error_metrics()
print(f"拟合RMSE: {error['rmse']:.6f} m")

# 生成曲面
X, Y, Z = fitter.generate_surface((-0.7, 0.7), (-0.4, 0.4), nx=40, ny=40)
```

---

## 2. 网格生成器 (MeshGenerator)

### API设计

```python
from scipy.interpolate import griddata
import numpy as np

class MeshGenerator:
    """反射面三角网格生成器"""

    def __init__(self, major_axis=1.2, minor_axis=0.6, grid_resolution=(30, 30)):
        """初始化网格生成器

        Args:
            major_axis: 椭圆长轴 [m]
            minor_axis: 椭圆短轴 [m]
            grid_resolution: 网格分辨率 (nx, ny)
        """
        self.a = major_axis / 2  # 半长轴
        self.b = minor_axis / 2  # 半短轴
        self.nx, self.ny = grid_resolution

    def generate_from_anchors(self, anchor_positions, method='paraboloid'):
        """根据锚点生成反射面网格

        Args:
            anchor_positions: 锚点坐标列表 [(x1, y1, z1), ...]
            method: 曲面生成方法 ('paraboloid' 或 'cubic')

        Returns:
            vertices: 顶点列表 [(x, y, z), ...]
            faces: 面片列表 [(v1, v2, v3), ...]
        """
        if method == 'paraboloid':
            return self._generate_paraboloid_mesh(anchor_positions)
        elif method == 'cubic':
            return self._generate_cubic_mesh(anchor_positions)
        else:
            raise ValueError(f"未知方法: {method}")

    def _generate_paraboloid_mesh(self, anchor_positions):
        """使用椭圆抛物面拟合生成网格"""
        # 拟合抛物面
        fitter = ParaboloidFitter(full_model=False)
        fitter.fit(anchor_positions)

        # 生成椭圆边界内的网格点
        theta = np.linspace(0, 2*np.pi, self.nx)
        r = np.linspace(0, 1, self.ny)
        T, R = np.meshgrid(theta, r)

        # 极坐标转笛卡尔坐标
        X = self.a * R * np.cos(T)
        Y = self.b * R * np.sin(T)

        # 计算Z值
        Z = fitter.evaluate(X, Y)

        # 生成顶点列表
        vertices = []
        for i in range(self.ny):
            for j in range(self.nx):
                vertices.append((X[i, j], Y[i, j], Z[i, j]))

        # 生成三角面片
        faces = []
        for i in range(self.ny - 1):
            for j in range(self.nx - 1):
                # 当前网格单元的四个顶点
                v0 = i * self.nx + j
                v1 = i * self.nx + (j + 1)
                v2 = (i + 1) * self.nx + (j + 1)
                v3 = (i + 1) * self.nx + j

                # 两个三角形
                faces.append((v0, v1, v2))
                faces.append((v0, v2, v3))

        return vertices, faces

    def _generate_cubic_mesh(self, anchor_positions):
        """使用三次插值生成网格"""
        # 准备插值点
        points = np.array([(x, y) for x, y, z in anchor_positions])
        values = np.array([z for x, y, z in anchor_positions])

        # 生成椭圆边界内的网格点
        theta = np.linspace(0, 2*np.pi, self.nx)
        r = np.linspace(0, 1, self.ny)
        T, R = np.meshgrid(theta, r)

        X = self.a * R * np.cos(T)
        Y = self.b * R * np.sin(T)

        # 三次插值计算Z值
        X_flat = X.flatten()
        Y_flat = Y.flatten()
        Z_flat = griddata(
            points, values,
            (X_flat, Y_flat),
            method='cubic',
            fill_value=np.nan
        )

        # 处理NaN值（椭圆外）
        mask = ~np.isnan(Z_flat)
        X_valid = X_flat[mask]
        Y_valid = Y_flat[mask]
        Z_valid = Z_flat[mask]

        # 重建索引映射
        valid_indices = np.where(mask)[0]

        # 生成顶点
        vertices = [(X_valid[i], Y_valid[i], Z_valid[i])
                    for i in range(len(X_valid))]

        # 生成面片（需要重新索引）
        # ... 略，需要根据valid_indices重新生成面片

        return vertices, []  # 简化版，实际需要完整实现

    def save_to_obj(self, vertices, faces, filepath):
        """保存为OBJ格式文件

        Args:
            vertices: 顶点列表
            faces: 面片列表
            filepath: 输出文件路径
        """
        with open(filepath, 'w') as f:
            f.write("# AstroMesh reflector mesh\n")
            f.write(f"# Vertices: {len(vertices)}\n")
            f.write(f"# Faces: {len(faces)}\n")

            # 写入顶点
            for v in vertices:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

            # 写入面片
            for face in faces:
                f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")
```

### 使用示例

```python
from spacedyn.utils.reflector_mesh import MeshGenerator

# 生成器
generator = MeshGenerator(major_axis=1.2, minor_axis=0.6, grid_resolution=(30, 30))

# 生成网格
vertices, faces = generator.generate_from_anchors(anchor_positions, method='paraboloid')

# 保存为OBJ文件
generator.save_to_obj(vertices, faces, "reflector_mesh.obj")

# 转换为MuJoCo格式
mujoconet, mujoco_faces = generator.convert_to_mujoco(vertices, faces)
```

---

## 3. 反射面网格类 (ReflectorMesh)

### API设计

```python
class ReflectorMesh:
    """反射面网格类"""

    def __init__(self, major_axis=1.2, minor_axis=0.6, grid_resolution=(30, 30)):
        """初始化反射面网格

        Args:
            major_axis: 椭圆长轴 [m]
            minor_axis: 椭圆短轴 [m]
            grid_resolution: 网格分辨率
        """
        self.major_axis = major_axis
        self.minor_axis = minor_axis
        self.grid_resolution = grid_resolution

        self.generator = MeshGenerator(major_axis, minor_axis, grid_resolution)
        self.fitter = ParaboloidFitter(full_model=False)

        self.vertices = None
        self.faces = None
        self.anchor_positions = None

    def update_from_anchors(self, anchor_positions):
        """根据锚点位置更新反射面网格

        Args:
            anchor_positions: 锚点坐标列表
        """
        self.anchor_positions = anchor_positions

        # 拟合曲面
        self.fitter.fit(anchor_positions)

        # 生成网格
        self.vertices, self.faces = self.generator.generate_from_anchors(
            anchor_positions, method='paraboloid'
        )

        return self.vertices, self.faces

    def get_mujoco_mesh_xml(self, mesh_name="reflector_mesh"):
        """生成MuJoCo mesh asset XML

        Args:
            mesh_name: mesh名称

        Returns:
            MuJoCo mesh XML字符串
        """
        if self.vertices is None or self.faces is None:
            raise ValueError("网格未生成，请先调用update_from_anchors()")

        vertex_str = ' '.join([f"{x:.6f} {y:.6f} {z:.6f}"
                              for x, y, z in self.vertices])
        face_str = ' '.join([f"{v0} {v1} {v2}"
                            for v0, v1, v2 in self.faces])

        xml = f'<mesh name="{mesh_name}" vertex="{vertex_str}" face="{face_str}"/>'
        return xml

    def get_fitting_error(self):
        """获取拟合误差

        Returns:
            dict: 误差指标
        """
        return self.fitter.get_error_metrics()

    def visualize(self, ax=None):
        """可视化反射面网格

        Args:
            ax: matplotlib轴对象（可选）
        """
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D

        if ax is None:
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='3d')

        # 绘制反射面
        if self.vertices is not None:
            vertices_array = np.array(self.vertices)
            ax.plot_trisurf(
                vertices_array[:, 0], vertices_array[:, 1], vertices_array[:, 2],
                alpha=0.7, cmap='viridis'
            )

        # 绘制锚点
        if self.anchor_positions is not None:
            anchor_array = np.array(self.anchor_positions)
            ax.scatter(anchor_array[:, 0], anchor_array[:, 1], anchor_array[:, 2],
                      c='red', s=100, label='Anchors')

        ax.set_xlabel('X [m]')
        ax.set_ylabel('Y [m]')
        ax.set_zlabel('Z [m]')
        ax.set_title('AstroMesh Reflector Surface')
        ax.legend()

        return ax
```

### 使用示例

```python
from spacedyn.utils.reflector_mesh import ReflectorMesh

# 创建反射面网格
reflector = ReflectorMesh(major_axis=1.2, minor_axis=0.6, grid_resolution=(30, 30))

# 根据锚点更新
vertices, faces = reflector.update_from_anchors(anchor_positions)

# 获取MuJoCo XML
mesh_xml = reflector.get_mujoco_mesh_xml(mesh_name="reflector_mesh")

# 查看拟合误差
error = reflector.get_fitting_error()
print(f"拟合RMSE: {error['rmse']:.6f} m")

# 可视化
reflector.visualize()
```

---

## 4. MuJoCo集成

### 在AstroMeshBuilder中使用

```python
# 在 astromesh_builder.py 中

class AstroMeshBuilder:
    def __init__(self, config: AstroMeshConfig):
        self.config = config
        self.reflector_mesh = ReflectorMesh(
            major_axis=config.reflector_major_axis,
            minor_axis=config.reflector_minor_axis,
            grid_resolution=(30, 30)
        )

    def build_with_deployed_mesh(self):
        """构建模型并生成展开后的反射面网格"""
        # 1. 先构建基本模型（hub + 连杆）
        model = self.build()

        # 2. 假设展开状态，计算锚点位置
        anchor_positions = self._calculate_deployed_anchor_positions()

        # 3. 生成反射面网格
        vertices, faces = self.reflector_mesh.update_from_anchors(anchor_positions)

        # 4. 生成mesh asset XML
        mesh_xml = self.reflector_mesh.get_mujoco_mesh_xml()

        # 5. 重新构建完整模型（包含反射面）
        return self._build_complete_model(mesh_xml)

    def _calculate_deployed_anchor_positions(self):
        """计算展开后的锚点位置

        假设所有铰链关节都在最大角度展开
        """
        anchor_positions = []
        num_ribs = self.config.truss_segments

        for i in range(num_ribs):
            # 每个连杆的展开参数
            angle_offset = i * (2 * np.pi / num_ribs)
            hinge1_angle = self.config.rib_config.hinge1_angle_range[1]
            hinge2_angle = self.config.rib_config.hinge2_angle_range[1]

            # 计算远端位置
            # ... 运动学计算 ...

            anchor_positions.append((x, y, z))

        return anchor_positions
```

---

## 测试用例

```python
import pytest
import numpy as np
from spacedyn.utils.reflector_mesh import ParaboloidFitter, MeshGenerator, ReflectorMesh

def test_paraboloid_fitter():
    """测试抛物面拟合器"""
    # 生成测试数据
    z0, a, b = 0.1, 0.5, 0.3
    anchor_positions = []
    for i in range(6):
        angle = i * np.pi / 3
        x = 0.6 * np.cos(angle)
        y = 0.3 * np.sin(angle)
        z = z0 + a*x**2 + b*y**2
        anchor_positions.append((x, y, z))

    # 拟合
    fitter = ParaboloidFitter()
    params = fitter.fit(anchor_positions)

    # 验证误差
    error = fitter.get_error_metrics()
    assert error['rmse'] < 1e-6

def test_mesh_generator():
    """测试网格生成器"""
    anchor_positions = [
        (0.6, 0.0, 0.15),
        (0.3, 0.52, 0.12),
        (-0.3, 0.52, 0.12),
        (-0.6, 0.0, 0.15),
        (-0.3, -0.52, 0.12),
        (0.3, -0.52, 0.12),
    ]

    generator = MeshGenerator(major_axis=1.2, minor_axis=0.6, grid_resolution=(10, 10))
    vertices, faces = generator.generate_from_anchors(anchor_positions)

    assert len(vertices) == 100  # 10x10网格
    assert len(faces) > 0

def test_reflector_mesh():
    """测试反射面网格类"""
    anchor_positions = [
        (0.6, 0.0, 0.15),
        (0.3, 0.52, 0.12),
        (-0.3, 0.52, 0.12),
        (-0.6, 0.0, 0.15),
        (-0.3, -0.52, 0.12),
        (0.3, -0.52, 0.12),
    ]

    reflector = ReflectorMesh(major_axis=1.2, minor_axis=0.6)
    vertices, faces = reflector.update_from_anchors(anchor_positions)

    assert vertices is not None
    assert faces is not None

    # 获取MuJoCo XML
    mesh_xml = reflector.get_mujoco_mesh_xml()
    assert '<mesh' in mesh_xml
    assert 'reflector_mesh' in mesh_xml
```

---

## 性能优化

### 1. 网格分辨率调整

根据应用场景调整网格密度：
- 动画演示：30x30 足够
- 精确仿真：50x50 或更高
- 实时渲染：20x20

### 2. 预计算

如果反射面形状固定，可以预计算并缓存网格：
```python
class CachedReflectorMesh(ReflectorMesh):
    def __init__(self, *args, cache_key=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.cache_key = cache_key
        self._cache = {}

    def update_from_anchors(self, anchor_positions):
        key = self._compute_cache_key(anchor_positions)
        if key in self._cache:
            return self._cache[key]

        result = super().update_from_anchors(anchor_positions)
        self._cache[key] = result
        return result
```

### 3. 并行计算

对于高分辨率网格，可以使用并行计算加速插值：
```python
from concurrent.futures import ThreadPoolExecutor

def parallel_mesh_generation(anchor_positions, num_threads=4):
    # ... 并行生成逻辑 ...
    pass
```

---

**文档版本**: v1.0
**创建日期**: 2026-02-19
**作者**: Auto Assistant
