"""Unit tests for control algorithms."""

import numpy as np
import pytest
from spacedyn.control import (
    PIDController,
    PDController,
    LQRController,
    AdaptiveController,
    RobustController,
    HInfinityController,
    MPCController,
    GainScheduledController
)


class TestPIDController:
    """Tests for PIDController."""

    def test_init(self):
        """Test controller initialization."""
        pid = PIDController(kp=1.0, ki=0.1, kd=0.5)
        assert pid.kp == 1.0
        assert pid.ki == 0.1
        assert pid.kd == 0.5
        assert pid.integral == 0.0

    def test_control_scalar(self):
        """Test control with scalar error."""
        pid = PIDController(kp=2.0, ki=0.1, kd=0.5, output_limits=(-10, 10))
        error = 1.0
        error_dot = 0.0
        control = pid.control(error, error_dot)

        # Should be proportional term only (no dt for integral)
        expected = pid.kp * error
        assert np.isclose(control[0], expected)

    def test_control_with_dt(self):
        """Test control with time step for integration."""
        pid = PIDController(kp=1.0, ki=1.0, kd=0.0)
        dt = 0.1

        # First step
        control1 = pid.control(1.0, dt=dt)
        expected1 = 1.0  # kp * error
        assert np.isclose(control1[0], expected1)

        # Second step (integral should accumulate)
        control2 = pid.control(1.0, dt=dt)
        expected2 = 1.0 + 0.1  # kp * error + ki * integral
        assert np.isclose(control2[0], expected2, atol=1e-6)

    def test_reset(self):
        """Test controller reset."""
        pid = PIDController(kp=1.0, ki=1.0, kd=0.0)
        pid.control(1.0, dt=0.1)
        assert pid.integral != 0.0

        pid.reset()
        assert pid.integral == 0.0
        assert pid.prev_error == 0.0

    def test_output_limits(self):
        """Test output saturation."""
        pid = PIDController(kp=100.0, output_limits=(-5.0, 5.0))
        control = pid.control(1.0)

        assert control[0] <= 5.0
        assert control[0] >= -5.0

    def test_vector_error(self):
        """Test with vector error."""
        pid = PIDController(kp=2.0, ki=0.0, kd=0.0)
        error = np.array([1.0, 2.0, 3.0])
        control = pid.control(error)

        expected = 2.0 * error
        np.testing.assert_array_almost_equal(control, expected)


class TestPDController:
    """Tests for PDController."""

    def test_init(self):
        """Test initialization."""
        pd = PDController(kp=2.0, kd=1.0)
        assert pd.pid.kp == 2.0
        assert pd.pid.kd == 1.0
        assert pd.pid.ki == 0.0

    def test_control(self):
        """Test PD control."""
        pd = PDController(kp=1.0, kd=0.5)
        error = 1.0
        error_dot = 0.5

        control = pd.control(error, error_dot)
        expected = 1.0 * error + 0.5 * error_dot
        assert np.isclose(control[0], expected)


class TestLQRController:
    """Tests for LQRController."""

    def test_init(self):
        """Test initialization."""
        A = np.eye(2)
        B = np.ones((2, 1))
        Q = np.eye(2)
        R = np.eye(1)

        lqr = LQRController(A, B, Q, R)
        assert lqr.K.shape == (1, 2)

    def test_control_regulation(self):
        """Test regulation to origin."""
        A = np.array([[0, 1], [0, 0]])
        B = np.array([[0], [1]])
        Q = np.eye(2)
        R = np.eye(1)

        lqr = LQRController(A, B, Q, R)

        state = np.array([1.0, 0.5])
        control = lqr.control(state)

        # Control should be in direction to reduce state
        assert control.shape == (1,)

    def test_control_setpoint(self):
        """Test setpoint tracking."""
        A = np.eye(2)
        B = np.ones((2, 1))
        Q = np.eye(2)
        R = np.eye(1)

        lqr = LQRController(A, B, Q, R)

        state = np.array([0.5, 0.5])
        target = np.array([1.0, 1.0])

        control = lqr.control(state, target)
        assert control.shape == (1,)

    def test_cost(self):
        """Test cost computation."""
        A = np.eye(2)
        B = np.ones((2, 1))
        Q = np.eye(2)
        R = np.eye(1)

        lqr = LQRController(A, B, Q, R)

        state = np.array([1.0, 1.0])
        cost = lqr.get_cost(state)

        assert cost >= 0


class TestAdaptiveController:
    """Tests for AdaptiveController."""

    def test_init(self):
        """Test initialization."""
        Am = np.array([[-1, 0], [0, -1]])
        Bm = np.eye(2)
        Cm = np.eye(2)

        adaptive = AdaptiveController((Am, Bm, Cm), adaptation_rate=1.0)
        assert adaptive.gamma == 1.0
        assert len(adaptive.theta_hat) == adaptive.n_inputs * adaptive.n_states + adaptive.n_inputs

    def test_reset(self):
        """Test reset."""
        Am = np.array([[-1, 0], [0, -1]])
        Bm = np.eye(2)
        Cm = np.eye(2)

        adaptive = AdaptiveController((Am, Bm, Cm))
        adaptive.xm = np.array([1.0, 2.0])

        adaptive.reset()
        np.testing.assert_array_almost_equal(adaptive.xm, np.zeros(2))


class TestRobustController:
    """Tests for RobustController."""

    def test_init(self):
        """Test initialization."""
        C = np.array([1, 0])
        robust = RobustController(C, reaching_law_gain=2.0)
        assert robust.K == 2.0

    def test_sliding_surface(self):
        """Test sliding surface computation."""
        C = np.array([[1, 0], [0, 1]])
        robust = RobustController(C)
        error = np.array([1.0, 2.0])

        s = robust.sliding_surface(error)
        expected = C @ error
        np.testing.assert_array_almost_equal(s, expected)

    def test_control(self):
        """Test control computation."""
        C = np.array([1, 0])
        robust = RobustController(C, reaching_law_gain=1.0)
        error = np.array([0.5])

        control = robust.control(error)
        assert isinstance(control, np.ndarray)


class TestHInfinityController:
    """Tests for HInfinityController."""

    def test_init(self):
        """Test initialization."""
        A = np.array([[-1, 0], [0, -1]])
        B = np.ones((2, 1))
        C = np.eye(2)
        D = np.zeros((2, 1))

        hinf = HInfinityController((A, B, C, D))
        assert hinf.K.shape == (1, 2)

    def test_control(self):
        """Test control computation."""
        A = np.array([[-1, 0], [0, -1]])
        B = np.ones((2, 1))
        C = np.eye(2)
        D = np.zeros((2, 1))

        hinf = HInfinityController((A, B, C, D))

        state = np.array([1.0, 1.0])
        control = hinf.control(state)

        assert control.shape == (1,)


class TestMPCController:
    """Tests for MPCController."""

    def test_init(self):
        """Test initialization."""
        A = np.array([[0.9, 0], [0, 0.9]])
        B = np.ones((2, 1))

        mpc = MPCController(A, B, prediction_horizon=10)
        assert mpc.N == 10
        assert mpc.M == 10

    def test_lqr_fallback(self):
        """Test LQR fallback when cvxpy is not available."""
        A = np.array([[0.9, 0], [0, 0.9]])
        B = np.ones((2, 1))

        mpc = MPCController(A, B, prediction_horizon=10)
        state = np.array([1.0, 1.0])

        control = mpc._lqr_fallback(state)
        assert control.shape == (1,)

    def test_set_horizons(self):
        """Test setting prediction and control horizons."""
        A = np.array([[0.9, 0], [0, 0.9]])
        B = np.ones((2, 1))

        mpc = MPCController(A, B, prediction_horizon=10)

        mpc.set_prediction_horizon(20)
        assert mpc.N == 20

        mpc.set_control_horizon(15)
        assert mpc.M == 15


class TestGainScheduledController:
    """Tests for GainScheduledController."""

    def test_init(self):
        """Test initialization."""
        points = [0.0, 1.0, 2.0]
        gains = [np.array([[1.0]]), np.array([[2.0]]), np.array([[3.0]])]

        gsc = GainScheduledController(points, gains)
        assert gsc.n_points == 3

    def test_interpolation(self):
        """Test gain interpolation."""
        points = [0.0, 1.0, 2.0]
        gains = [np.array([[1.0]]), np.array([[2.0]]), np.array([[3.0]])]

        gsc = GainScheduledController(points, gains)

        # Interpolate at 0.5
        gain = gsc.get_gain(0.5)
        expected = 1.5
        np.testing.assert_array_almost_equal(gain, np.array([[expected]]))

    def test_control(self):
        """Test control with scheduling."""
        points = [0.0, 1.0, 2.0]
        gains = [np.array([[1.0]]), np.array([[2.0]]), np.array([[3.0]])]

        gsc = GainScheduledController(points, gains)
        state = np.array([1.0])

        control = gsc.control(state, scheduling_var=1.0)
        expected = 2.0
        np.testing.assert_array_almost_equal(control, np.array([expected]))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
