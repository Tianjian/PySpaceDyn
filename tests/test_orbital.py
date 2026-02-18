"""Tests for orbital dynamics module."""

import numpy as np
import pytest
from spacedyn.orbital import (
    OrbitalDynamics,
    AttitudeDynamics,
    AttitudeState,
    OrbitalElements,
    KeplerOrbit,
)


class TestOrbitalElements:
    """Tests for OrbitalElements class."""

    def test_initialization(self):
        """Test orbital elements initialization."""
        oe = OrbitalElements(
            a=7000e3, e=0.01, i=np.radians(28.5),
            omega=0.0, Omega=0.0, M0=0.0
        )
        assert oe.a == 7000e3
        assert oe.e == 0.01
        assert np.isclose(oe.period, 2 * np.pi * np.sqrt(oe.a**3 / 3.986004418e14))

    def test_to_state_vector(self):
        """Test conversion to state vector."""
        oe = OrbitalElements(
            a=7000e3, e=0.0, i=0.0,
            omega=0.0, Omega=0.0, M0=0.0
        )
        r, v = oe.to_state_vector(0.0)
        assert len(r) == 3
        assert len(v) == 3
        assert np.isclose(np.linalg.norm(r), oe.a)

    def test_from_state_vector(self):
        """Test conversion from state vector."""
        r = np.array([7000e3, 0, 0])
        v = np.array([0, 7500, 0])
        oe = OrbitalElements.from_state_vector(r, v)
        assert oe.a > 0
        assert 0 <= oe.e < 1


class TestKeplerOrbit:
    """Tests for KeplerOrbit class."""

    def test_propagation(self):
        """Test orbit propagation."""
        oe = OrbitalElements(
            a=7000e3, e=0.0, i=0.0,
            omega=0.0, Omega=0.0, M0=0.0
        )
        orbit = KeplerOrbit(oe)

        r1, v1 = orbit.propagate(0.0)
        r2, v2 = orbit.propagate(1000.0)

        assert len(r1) == 3
        assert len(v1) == 3
        assert len(r2) == 3
        assert len(v2) == 3

    def test_get_period(self):
        """Test period calculation."""
        oe = OrbitalElements(
            a=7000e3, e=0.0, i=0.0,
            omega=0.0, Omega=0.0, M0=0.0
        )
        orbit = KeplerOrbit(oe)
        period = orbit.get_period()
        assert period > 0


class TestOrbitalDynamics:
    """Tests for OrbitalDynamics class."""

    def test_two_body_acceleration(self):
        """Test two-body acceleration."""
        r = np.array([7000e3, 0, 0])
        acc = OrbitalDynamics.two_body_acceleration(r)
        assert len(acc) == 3
        assert np.linalg.norm(acc) > 0
        # Acceleration should be toward origin
        assert np.dot(acc, r) < 0

    def test_j2_perturbation(self):
        """Test J2 perturbation."""
        r = np.array([7000e3, 0, 0])
        acc_j2 = OrbitalDynamics.j2_perturbation(r)
        assert len(acc_j2) == 3
        # J2 should have z-component for non-zero z position
        r_z = np.array([7000e3, 0, 100e3])
        acc_j2_z = OrbitalDynamics.j2_perturbation(r_z)
        assert abs(acc_j2_z[2]) > 0

    def test_propagation(self):
        """Test state propagation."""
        state = np.array([7000e3, 0, 0, 0, 7500, 0])
        dt = 10.0
        new_state = OrbitalDynamics.propagate(state, dt)
        assert len(new_state) == 6
        assert not np.allclose(new_state, state)

    def test_hohmann_transfer(self):
        """Test Hohmann transfer calculation."""
        r1 = 7000e3
        r2 = 8000e3
        a_t, t_t, dv1, dv2 = OrbitalDynamics.hohmann_transfer(r1, r2)
        assert a_t > 0
        assert t_t > 0
        assert dv1 > 0
        assert dv2 > 0


class TestAttitudeDynamics:
    """Tests for AttitudeDynamics class."""

    def test_quaternion_multiply(self):
        """Test quaternion multiplication."""
        q1 = np.array([1, 0, 0, 0])
        q2 = np.array([1, 0, 0, 0])
        q = AttitudeDynamics.quaternion_multiply(q1, q2)
        assert np.allclose(q, q1)

    def test_quaternion_conjugate(self):
        """Test quaternion conjugate."""
        q = np.array([0.707, 0.707, 0, 0])
        q_conj = AttitudeDynamics.quaternion_conjugate(q)
        assert np.allclose(q_conj, np.array([0.707, -0.707, 0, 0]))

    def test_quaternion_to_rotation_matrix(self):
        """Test quaternion to rotation matrix conversion."""
        q = np.array([1, 0, 0, 0])
        R = AttitudeDynamics.quaternion_to_rotation_matrix(q)
        assert R.shape == (3, 3)
        assert np.allclose(R, np.eye(3))

    def test_euler_dynamics(self):
        """Test Euler's equations."""
        omega = np.array([0.1, 0.1, 0.1])
        I = np.diag([10, 10, 10])
        alpha = AttitudeDynamics.euler_dynamics(omega, I, np.zeros(3))
        assert len(alpha) == 3
        # For sphere with no torque, angular velocity is constant
        assert np.allclose(alpha, np.zeros(3), atol=1e-10)

    def test_propagate(self):
        """Test attitude propagation."""
        state = AttitudeState(
            q=np.array([1, 0, 0, 0]),
            omega=np.array([0.1, 0, 0])
        )
        I = np.diag([10, 10, 10])
        dt = 0.1
        new_state = AttitudeDynamics.propagate(state, dt, I)
        assert len(new_state.q) == 4
        assert len(new_state.omega) == 3
        assert np.isclose(np.linalg.norm(new_state.q), 1.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
