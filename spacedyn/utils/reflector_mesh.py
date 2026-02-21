"""Reflector mesh generation for AstroMesh umbrella deployment.

This module provides functionality to:
1. Fit an elliptical paraboloid from anchor point positions
2. Generate triangular mesh vertices and faces
3. Create MuJoCo-compatible mesh assets for visualization
"""

import numpy as np
from typing import Tuple, List, Optional


class EllipticalParaboloidFitter:
    """Fit an elliptical paraboloid to anchor points.

    Equation: z = a*x^2 + b*y^2 + c*x + d*y + e
    Where the paraboloid is centered at (0, 0, 0) with Z as the focal axis.
    """

    def __init__(self):
        self.coefficients = None  # (a, b, c, d, e)
        self.focal_length = None
        self.center = None

    def fit(self, anchor_points: np.ndarray) -> np.ndarray:
        """Fit elliptical paraboloid to anchor points.

        Args:
            anchor_points: Array of shape (N, 3) containing (x, y, z) coordinates

        Returns:
            Coefficients (a, b, c, d, e) of the fitted paraboloid
        """
        # Extract coordinates
        x = anchor_points[:, 0]
        y = anchor_points[:, 1]
        z = anchor_points[:, 2]

        # Build design matrix for least squares: A * coeffs = z
        # Design matrix columns: x^2, y^2, x, y, 1
        A = np.column_stack([x**2, y**2, x, y, np.ones_like(x)])

        # Solve least squares
        coeffs, residuals, rank, singular_values = np.linalg.lstsq(A, z, rcond=None)

        self.coefficients = coeffs
        a, b, c, d, e = coeffs

        # Calculate focal length from curvature coefficients
        # For paraboloid z = a*x^2 + b*y^2, focal lengths are:
        # fx = 1/(4*a), fy = 1/(4*b)
        if abs(a) > 1e-10 and abs(b) > 1e-10:
            fx = 1 / (4 * a) if a != 0 else None
            fy = 1 / (4 * b) if b != 0 else None
            self.focal_length = (fx, fy)
        else:
            self.focal_length = None

        # Find center (vertex) by setting gradients to zero
        # dz/dx = 2*a*x + c = 0 => x = -c/(2*a)
        # dz/dy = 2*b*y + d = 0 => y = -d/(2*b)
        if abs(a) > 1e-10 and abs(b) > 1e-10:
            center_x = -c / (2 * a)
            center_y = -d / (2 * b)
            center_z = e - a * center_x**2 - b * center_y**2
            self.center = (center_x, center_y, center_z)
        else:
            self.center = (0, 0, 0)

        return coeffs

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Evaluate paraboloid at given (x, y) coordinates.

        Args:
            x: X coordinates
            y: Y coordinates

        Returns:
            Z coordinates
        """
        if self.coefficients is None:
            raise ValueError("Must call fit() before evaluate()")

        a, b, c, d, e = self.coefficients
        z = a * x**2 + b * y**2 + c * x + d * y + e
        return z

    def get_focal_length(self) -> Optional[Tuple[float, float]]:
        """Get focal length of the paraboloid.

        Returns:
            Tuple of (fx, fy) focal lengths in X and Y directions
        """
        return self.focal_length


class ReflectorMeshGenerator:
    """Generate triangular mesh for AstroMesh reflector."""

    def __init__(self, radial_segments: int = 24, angular_segments: int = 36):
        """Initialize mesh generator.

        Args:
            radial_segments: Number of segments in radial direction
            angular_segments: Number of segments in angular direction
        """
        self.radial_segments = radial_segments
        self.angular_segments = angular_segments

    def generate(self, fitter: EllipticalParaboloidFitter,
                 max_radius: float) -> Tuple[np.ndarray, np.ndarray]:
        """Generate triangular mesh vertices and faces.

        Args:
            fitter: Fitted elliptical paraboloid
            max_radius: Maximum radius of the mesh

        Returns:
            Tuple of (vertices, faces):
                vertices: (N, 3) array of vertex positions
                faces: (M, 3) array of triangle indices
        """
        # Generate polar grid
        radii = np.linspace(0, max_radius, self.radial_segments)
        angles = np.linspace(0, 2 * np.pi, self.angular_segments, endpoint=False)

        vertices = []
        faces = []

        # Generate vertices
        for r in radii:
            for theta in angles:
                x = r * np.cos(theta)
                y = r * np.sin(theta)
                z = fitter.evaluate(np.array([x]), np.array([y]))[0]
                vertices.append([x, y, z])

        vertices = np.array(vertices)

        # Generate faces with double-sided rendering
        # Each triangle is added twice with opposite winding order
        for i in range(self.radial_segments - 1):
            for j in range(self.angular_segments):
                # Indices of current ring and next ring
                j_next = (j + 1) % self.angular_segments
                v0 = i * self.angular_segments + j
                v1 = i * self.angular_segments + j_next
                v2 = (i + 1) * self.angular_segments + j
                v3 = (i + 1) * self.angular_segments + j_next

                # Two triangles per quad (front face)
                faces.append([v0, v2, v1])
                faces.append([v1, v2, v3])

                # Two triangles per quad (back face - reverse winding order)
                faces.append([v1, v2, v0])
                faces.append([v3, v2, v1])

        faces = np.array(faces)

        return vertices, faces

    def generate_edge_mesh(self, max_radius: float) -> Tuple[np.ndarray, np.ndarray]:
        """Generate mesh with vertices constrained to anchor points on edge.

        Args:
            max_radius: Maximum radius of the mesh

        Returns:
            Tuple of (vertices, faces)
        """
        # Generate polar grid with edge vertices
        radii = np.linspace(0, max_radius, self.radial_segments)
        angles = np.linspace(0, 2 * np.pi, self.angular_segments, endpoint=False)

        vertices = []

        # Inner vertices
        for r in radii[:-1]:
            for theta in angles:
                x = r * np.cos(theta)
                y = r * np.sin(theta)
                z = 0  # Will be fitted
                vertices.append([x, y, z])

        # Edge vertices (will be constrained to anchor points)
        for theta in angles:
            x = max_radius * np.cos(theta)
            y = max_radius * np.sin(theta)
            z = 0
            vertices.append([x, y, z])

        vertices = np.array(vertices)

        # Generate faces (same as regular mesh)
        faces = []
        for i in range(self.radial_segments - 1):
            for j in range(self.angular_segments):
                j_next = (j + 1) % self.angular_segments
                v0 = i * self.angular_segments + j
                v1 = i * self.angular_segments + j_next
                v2 = (i + 1) * self.angular_segments + j
                v3 = (i + 1) * self.angular_segments + j_next
                faces.append([v0, v2, v1])
                faces.append([v1, v2, v3])

        faces = np.array(faces)

        return vertices, faces

    def get_anchor_indices(self, angular_segments: Optional[int] = None) -> np.ndarray:
        """Get indices of edge vertices in the mesh.

        Args:
            angular_segments: Number of angular segments (uses default if None)

        Returns:
            Array of vertex indices
        """
        if angular_segments is None:
            angular_segments = self.angular_segments

        # Edge vertices are the last angular_segments vertices
        total_vertices = self.radial_segments * angular_segments
        edge_indices = np.arange(
            total_vertices - angular_segments,
            total_vertices
        )

        return edge_indices


def create_reflector_mesh_from_anchors(
    anchor_points: np.ndarray,
    radial_segments: int = 24,
    angular_segments: int = 36
) -> Tuple[np.ndarray, np.ndarray, EllipticalParaboloidFitter]:
    """Create reflector mesh from anchor point positions.

    Args:
        anchor_points: Array of shape (N, 3) containing anchor positions
        radial_segments: Number of radial segments
        angular_segments: Number of angular segments

    Returns:
        Tuple of (vertices, faces, fitter)
    """
    # Fit elliptical paraboloid
    fitter = EllipticalParaboloidFitter()
    fitter.fit(anchor_points)

    # Calculate max radius from anchor points
    radii = np.sqrt(anchor_points[:, 0]**2 + anchor_points[:, 1]**2)
    max_radius = np.max(radii)

    # Generate mesh
    generator = ReflectorMeshGenerator(radial_segments, angular_segments)
    vertices, faces = generator.generate(fitter, max_radius)

    return vertices, faces, fitter


def generate_mujoco_mesh_asset(
    name: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    scale: float = 1.0,
    rgba: Tuple[float, float, float, float] = (0.9, 0.9, 0.9, 0.3)
) -> str:
    """Generate MuJoCo mesh asset XML string.

    Args:
        name: Name of the mesh
        vertices: (N, 3) array of vertex positions
        faces: (M, 3) array of triangle indices
        scale: Scale factor for the mesh
        rgba: Color (r, g, b, a)

    Returns:
        XML string for the mesh asset
    """
    # Flatten vertices
    v_flat = vertices.flatten() * scale
    v_str = ' '.join(f'{v:.6f}' for v in v_flat)

    # Flatten faces (convert to 0-based)
    f_flat = faces.flatten()
    f_str = ' '.join(f'{int(f)}' for f in f_flat)

    xml = f"""    <asset>
        <mesh name="{name}"
              vertex="{v_str}"
              face="{f_str}"/>
    </asset>"""

    return xml


def generate_mujoco_geom(name: str, mesh_name: str,
                         rgba: Tuple[float, float, float, float] = (0.9, 0.9, 0.9, 0.3),
                         friction: Tuple[float, float] = (0.5, 0.5)) -> str:
    """Generate MuJoCo geom XML string.

    Args:
        name: Name of the geom
        mesh_name: Name of the mesh asset
        rgba: Color (r, g, b, a)
        friction: Friction coefficients (sliding, torsional)

    Returns:
        XML string for the geom
    """
    xml = f"""    <geom name="{name}"
          type="mesh"
          mesh="{mesh_name}"
          rgba="{rgba[0]:.2f} {rgba[1]:.2f} {rgba[2]:.2f} {rgba[3]:.2f}"
          friction="{friction[0]} {friction[1]}"/>"""

    return xml
