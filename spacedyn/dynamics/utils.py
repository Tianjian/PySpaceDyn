"""Utility functions for dynamics calculations."""

import numpy as np


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vector cross product.

    Args:
        a: 3-element vector
        b: 3-element vector

    Returns:
        np.ndarray: Cross product a x b
    """
    return np.array([
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0]
    ])


def tilde(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix from vector for cross product.

    tilde(v) @ w = cross(v, w)

    Args:
        v: 3-element vector

    Returns:
        np.ndarray: 3x3 skew-symmetric matrix
    """
    return np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ])


def vec_mat_mul(v: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Multiply vector by matrix: v * M.

    Args:
        v: 3-element vector
        M: 3x3 matrix

    Returns:
        np.ndarray: Result vector
    """
    return np.array([v[0]*M[0,0] + v[1]*M[1,0] + v[2]*M[2,0],
                     v[0]*M[0,1] + v[1]*M[1,1] + v[2]*M[2,1],
                     v[0]*M[0,2] + v[1]*M[1,2] + v[2]*M[2,2]])


def normalize(v: np.ndarray) -> np.ndarray:
    """Normalize a vector to unit length.

    Args:
        v: Input vector

    Returns:
        np.ndarray: Normalized vector
    """
    norm = np.linalg.norm(v)
    if norm > 1e-10:
        return v / norm
    return np.zeros_like(v)


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """Compute angle between two vectors.

    Args:
        a: First vector
        b: Second vector

    Returns:
        float: Angle in radians [0, pi]
    """
    a_norm = normalize(a)
    b_norm = normalize(b)
    cos_angle = np.clip(np.dot(a_norm, b_norm), -1.0, 1.0)
    return np.arccos(cos_angle)


def rotation_matrix_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """Create rotation matrix from axis-angle representation.

    Args:
        axis: 3-element rotation axis (will be normalized)
        angle: Rotation angle in radians

    Returns:
        np.ndarray: 3x3 rotation matrix
    """
    axis = normalize(axis)
    c = np.cos(angle)
    s = np.sin(angle)
    t = 1 - c

    x, y, z = axis

    return np.array([
        [t*x*x + c,     t*x*y - z*s,   t*x*z + y*s],
        [t*x*y + z*s,   t*y*y + c,     t*y*z - x*s],
        [t*x*z - y*s,   t*y*z + x*s,   t*z*z + c]
    ])


def quaternion_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """Create quaternion from axis-angle representation.

    Args:
        axis: 3-element rotation axis (will be normalized)
        angle: Rotation angle in radians

    Returns:
        np.ndarray: 4-element quaternion [q0, q1, q2, q3]
    """
    axis = normalize(axis)
    half_angle = angle / 2.0

    q0 = np.cos(half_angle)
    q123 = np.sin(half_angle) * axis

    return np.array([q0, q123[0], q123[1], q123[2]])


def rotation_matrix_from_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute rotation matrix that rotates vector a to vector b.

    Args:
        a: Initial vector
        b: Target vector

    Returns:
        np.ndarray: 3x3 rotation matrix
    """
    a = normalize(a)
    b = normalize(b)

    v = cross(a, b)
    s = np.linalg.norm(v)
    c = np.dot(a, b)

    if s < 1e-10:
        # Vectors are parallel
        if c > 0:
            return np.eye(3)  # Same direction
        else:
            # Opposite direction - rotate 180 deg about any perpendicular axis
            # Use the axis corresponding to the smallest component of a
            if abs(a[0]) <= abs(a[1]) and abs(a[0]) <= abs(a[2]):
                axis = np.array([1, 0, 0])
            elif abs(a[1]) <= abs(a[0]) and abs(a[1]) <= abs(a[2]):
                axis = np.array([0, 1, 0])
            else:
                axis = np.array([0, 0, 1])
            axis = normalize(cross(a, axis))
            return rotation_matrix_from_axis_angle(axis, np.pi)

    # Skew-symmetric matrix
    vx = tilde(v)

    # Rodrigues' rotation formula
    R = np.eye(3) + vx + vx @ vx * ((1 - c) / (s**2))

    return R
