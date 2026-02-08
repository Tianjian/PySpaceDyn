"""Tests for coordinate transformations."""

import numpy as np
import pytest
from spacedyn.dynamics import CoordinateTransforms


class TestRPYConversion:
    """Test RPY to/from direction cosine matrix conversions."""

    def test_rpy2dc_zero(self):
        """Test zero rotation."""
        rpy = np.array([0.0, 0.0, 0.0])
        dc = CoordinateTransforms.rpy2dc(rpy)
        expected = np.eye(3)
        np.testing.assert_allclose(dc, expected, rtol=1e-10)

    def test_rpy2dc_identity(self):
        """Test that rpy2dc and dc2rpy are inverses."""
        rpy_original = np.array([0.3, -0.2, 0.5])
        dc = CoordinateTransforms.rpy2dc(rpy_original)
        rpy_recovered = CoordinateTransforms.dc2rpy(dc)
        np.testing.assert_allclose(rpy_original, rpy_recovered, rtol=1e-10)

    def test_rpy2dc_roll(self):
        """Test pure roll rotation."""
        angle = np.pi / 4
        rpy = np.array([angle, 0.0, 0.0])
        dc = CoordinateTransforms.rpy2dc(rpy)

        # Check rotation about X axis
        expected = np.array([
            [1, 0, 0],
            [0, np.cos(angle), -np.sin(angle)],
            [0, np.sin(angle), np.cos(angle)]
        ])
        np.testing.assert_allclose(dc, expected, rtol=1e-10)

    def test_rpy2dc_pitch(self):
        """Test pure pitch rotation."""
        angle = np.pi / 6
        rpy = np.array([0.0, angle, 0.0])
        dc = CoordinateTransforms.rpy2dc(rpy)

        # Check rotation about Y axis
        expected = np.array([
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)]
        ])
        np.testing.assert_allclose(dc, expected, rtol=1e-10)

    def test_rpy2dc_yaw(self):
        """Test pure yaw rotation."""
        angle = np.pi / 3
        rpy = np.array([0.0, 0.0, angle])
        dc = CoordinateTransforms.rpy2dc(rpy)

        # Check rotation about Z axis
        expected = np.array([
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1]
        ])
        np.testing.assert_allclose(dc, expected, rtol=1e-10)


class TestQuaternionConversion:
    """Test quaternion to/from direction cosine matrix conversions."""

    def test_qtn2dc_zero(self):
        """Test identity quaternion."""
        qtn = np.array([1.0, 0.0, 0.0, 0.0])
        dc = CoordinateTransforms.qtn2dc(qtn)
        expected = np.eye(3)
        np.testing.assert_allclose(dc, expected, rtol=1e-10)

    def test_qtn2dc_dc2qtn_identity(self):
        """Test that qtn2dc and dc2qtn are inverses."""
        qtn_original = np.array([0.707, 0.0, 0.707, 0.0])
        dc = CoordinateTransforms.qtn2dc(qtn_original)
        qtn_recovered = CoordinateTransforms.dc2qtn(dc)

        # Normalize recovered quaternion
        qtn_recovered = CoordinateTransforms.normalize_quaternion(qtn_recovered)

        # Quaternions q and -q represent the same rotation
        # Use larger tolerance due to numerical precision
        np.testing.assert_allclose(
            abs(qtn_original), abs(qtn_recovered), rtol=1e-3
        )

    def test_qtn2dc_rpy_consistency(self):
        """Test quaternion and RPY conversions produce same result."""
        rpy = np.array([0.3, -0.2, 0.5])
        dc_rpy = CoordinateTransforms.rpy2dc(rpy)
        qtn = CoordinateTransforms.dc2qtn(dc_rpy)
        dc_qtn = CoordinateTransforms.qtn2dc(qtn)

        np.testing.assert_allclose(dc_rpy, dc_qtn, rtol=1e-10)

    def test_normalize_quaternion(self):
        """Test quaternion normalization."""
        qtn = np.array([2.0, 0.0, 0.0, 0.0])
        qtn_norm = CoordinateTransforms.normalize_quaternion(qtn)
        expected = np.array([1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(qtn_norm, expected, rtol=1e-10)

    def test_quaternion_conjugate(self):
        """Test quaternion conjugate."""
        qtn = np.array([1.0, 2.0, 3.0, 4.0])
        qtn_conj = CoordinateTransforms.quat_conjugate(qtn)
        expected = np.array([1.0, -2.0, -3.0, -4.0])
        np.testing.assert_allclose(qtn_conj, expected, rtol=1e-10)

    def test_quaternion_multiply(self):
        """Test quaternion multiplication."""
        q1 = np.array([1.0, 0.0, 0.0, 0.0])
        q2 = np.array([0.0, 1.0, 0.0, 0.0])
        q12 = CoordinateTransforms.quat_multiply(q1, q2)
        np.testing.assert_allclose(q12, q2, rtol=1e-10)


class TestQuaternionDerivative:
    """Test quaternion derivative computation."""

    def test_w2dQtn_zero_velocity(self):
        """Test zero angular velocity gives zero derivative."""
        qtn = np.array([1.0, 0.0, 0.0, 0.0])
        w = np.array([0.0, 0.0, 0.0])
        dqdt = CoordinateTransforms.w2dQtn(qtn, w)
        expected = np.zeros(4)
        np.testing.assert_allclose(dqdt, expected, rtol=1e-10)

    def test_w2dQtn_constant_rotation(self):
        """Test constant rotation rate."""
        qtn = np.array([1.0, 0.0, 0.0, 0.0])
        omega = 2 * np.pi  # 1 Hz rotation
        w = np.array([0.0, 0.0, omega])

        # Analytical derivative at t=0
        dqdt_analytical = CoordinateTransforms.w2dQtn(qtn, w)
        expected = np.array([0.0, 0.0, 0.0, omega * 0.5])  # dqdt = 0.5 * [0, 0, 0, omega]

        np.testing.assert_allclose(dqdt_analytical, expected, rtol=1e-10)
