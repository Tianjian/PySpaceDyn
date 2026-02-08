"""
Unit tests for control algorithms.
"""

import pytest
import numpy as np
from spacedyn.control import (
    PIDController,
    PDController,
    LQRController,
    FeedforwardController,
    CascadeController
)


class TestPIDController:
    """Test PID controller."""

    def test_pid_initialization(self):
        """Test PID controller initialization."""
        pid = PIDController(kp=1.0, ki=0.1, kd=0.01)
        assert pid.kp == 1.0
        assert pid.ki == 0.1
        assert pid.kd == 0.01
        assert pid.integral == 0.0
        assert pid.prev_error == 0.0

    def test_pid_proportional_only(self):
        """Test PID controller with only proportional term."""
        pid = PIDController(kp=2.0, ki=0.0, kd=0.0)

        error = np.array([1.0, -0.5])
        output = pid.control(error)

        expected = 2.0 * error
        assert np.allclose(output, expected)

    def test_pid_integral_term(self):
        """Test PID controller integral term."""
        pid = PIDController(kp=0.0, ki=1.0, kd=0.0)

        error = np.array([1.0])
        dt = 0.1

        output = pid.control(error, dt=dt)
        assert pid.integral == pytest.approx(0.1)  # integral = error * dt

        output2 = pid.control(error, dt=dt)
        assert pid.integral == pytest.approx(0.2)  # integral += error * dt

    def test_pid_derivative_term(self):
        """Test PID controller derivative term."""
        pid = PIDController(kp=0.0, ki=0.0, kd=1.0)

        error = np.array([1.0])
        error_dot = np.array([0.5])

        output = pid.control(error, error_dot=error_dot)
        assert output == pytest.approx(0.5)

    def test_pid_numerical_derivative(self):
        """Test PID controller numerical derivative."""
        pid = PIDController(kp=0.0, ki=0.0, kd=1.0)

        error1 = np.array([1.0])
        dt = 0.1

        pid.control(error1, dt=dt)
        assert pid.prev_error == pytest.approx(1.0)

        error2 = np.array([1.5])
        output = pid.control(error2, dt=dt)

        # derivative = (error2 - error1) / dt = (1.5 - 1.0) / 0.1 = 5.0
        expected_derivative = (1.5 - 1.0) / 0.1
        assert output == pytest.approx(expected_derivative)

    def test_pid_output_limits(self):
        """Test PID controller output limits."""
        pid = PIDController(kp=10.0, ki=0.0, kd=0.0, output_limits=(-5.0, 5.0))

        error = np.array([1.0])
        output = pid.control(error)

        # 10.0 * 1.0 = 10.0, but limited to 5.0
        assert output == pytest.approx(5.0)

        error = np.array([-1.0])
        output = pid.control(error)

        # 10.0 * (-1.0) = -10.0, but limited to -5.0
        assert output == pytest.approx(-5.0)

    def test_pid_reset(self):
        """Test PID controller reset."""
        pid = PIDController(kp=1.0, ki=0.1, kd=0.01)

        error = np.array([1.0])
        pid.control(error, dt=0.1)

        # State should have changed
        assert pid.integral != 0.0
        assert pid.prev_error != 0.0

        # Reset
        pid.reset()

        # State should be back to initial
        assert pid.integral == 0.0
        assert pid.prev_error == 0.0

    def test_pid_step_response(self):
        """Test PID controller step response."""
        pid = PIDController(kp=5.0, ki=2.0, kd=1.0, output_limits=(-100, 100))

        dt = 0.01
        target = 1.0
        current = 0.0

        # Simulate a few steps
        for _ in range(100):
            error = np.array([target - current])
            output = pid.control(error, dt=dt)

            # Update state (simple integrator)
            current += output[0] * dt

        # After simulation, should have moved toward target
        # The exact value depends on tuning, just verify it's not still at 0
        assert abs(target - current) < 1.0  # Reasonable convergence


class TestPDController:
    """Test PD controller."""

    def test_pd_initialization(self):
        """Test PD controller initialization."""
        pd = PDController(kp=2.0, kd=0.5)
        assert pd.pid.kp == 2.0
        assert pd.pid.kd == 0.5

    def test_pd_control(self):
        """Test PD controller."""
        pd = PDController(kp=2.0, kd=1.0)

        error = np.array([1.0])
        error_dot = np.array([0.5])

        output = pd.control(error, error_dot=error_dot)

        # output = Kp * error + Kd * error_dot = 2.0 * 1.0 + 1.0 * 0.5 = 2.5
        expected = 2.0 * 1.0 + 1.0 * 0.5
        assert output[0] == pytest.approx(expected)


class TestLQRController:
    """Test LQR controller."""

    def test_lqr_initialization(self):
        """Test LQR controller initialization."""
        A = np.array([[0, 1], [-1, 0]])
        B = np.array([[0], [1]])
        Q = np.eye(2)
        R = np.eye(1)

        lqr = LQRController(A, B, Q, R)

        # Check that gain matrix K is computed
        assert lqr.K is not None
        assert lqr.K.shape == (1, 2)

    def test_lqr_control(self):
        """Test LQR controller."""
        A = np.array([[0, 1], [-1, 0]])
        B = np.array([[0], [1]])
        Q = np.eye(2)
        R = np.eye(1)

        lqr = LQRController(A, B, Q, R)

        state = np.array([1.0, 0.5])
        output = lqr.control(state)

        # Check output shape
        assert output.shape == (1,)

    def test_lqr_with_target(self):
        """Test LQR controller with non-zero target."""
        A = np.array([[0, 1], [-1, 0]])
        B = np.array([[0], [1]])
        Q = np.eye(2)
        R = np.eye(1)

        lqr = LQRController(A, B, Q, R)

        state = np.array([1.0, 0.5])
        target = np.array([0.0, 0.0])

        output = lqr.control(state, target_state=target)

        # Check output shape
        assert output.shape == (1,)


class TestFeedforwardController:
    """Test feedforward controller."""

    def test_feedforward_initialization(self):
        """Test feedforward controller initialization."""
        # Feedforward controller needs a forward model function
        def dummy_model(state):
            return np.array([1.0])

        ff = FeedforwardController(dummy_model)

        assert ff is not None
        assert ff.forward_model == dummy_model

    def test_feedforward_control(self):
        """Test feedforward control."""
        def simple_model(state):
            return np.array([1.0, 2.0])

        ff = FeedforwardController(simple_model)

        state = np.array([1.0, 0.5])
        desired_acceleration = np.array([0.1, 0.2])

        # Feedforward control output
        output = ff.control(state, desired_acceleration)

        # Should return the model prediction
        assert output is not None


class TestCascadeController:
    """Test cascade controller."""

    def test_cascade_initialization(self):
        """Test cascade controller initialization."""
        outer = PIDController(kp=1.0, ki=0.1, kd=0.01)
        inner = PIDController(kp=2.0, ki=0.2, kd=0.02)

        cascade = CascadeController(outer, inner)

        assert cascade.outer_controller == outer
        assert cascade.inner_controller == inner

    def test_cascade_control(self):
        """Test cascade control."""
        outer = PIDController(kp=1.0, ki=0.0, kd=0.0)
        inner = PIDController(kp=2.0, ki=0.0, kd=0.0)

        cascade = CascadeController(outer, inner)

        outer_error = np.array([1.0])
        inner_error = np.array([0.5])

        output = cascade.control(outer_error, inner_error)

        # Outer output becomes inner reference
        # Inner output is final control
        assert output is not None
        assert isinstance(output, np.ndarray)


class TestControllerStability:
    """Test controller stability properties."""

    def test_pid_stability(self):
        """Test that PID controller can stabilize a simple system."""
        # Simple integrator: x_dot = u
        pid = PIDController(kp=1.0, ki=0.5, kd=0.1, output_limits=(-10, 10))

        dt = 0.01
        target = 1.0
        current = 0.0

        # Simulate
        for _ in range(500):
            error = np.array([target - current])
            u = pid.control(error, dt=dt)
            current += u[0] * dt

        # Should converge (or at least move in right direction)
        # The exact convergence depends on tuning
        assert abs(target - current) < 0.5  # Reasonable convergence tolerance

    def test_pd_damping(self):
        """Test that PD controller provides damping."""
        # Simple mass-spring-damper: x_ddot = -k*x - c*x_dot
        # PD controller: u = Kp*error + Kd*error_dot
        pd = PDController(kp=10.0, kd=5.0)

        dt = 0.01
        target = 0.0
        current = 1.0
        velocity = 0.0

        # Simulate
        for _ in range(500):
            error = np.array([target - current])
            u = pd.control(error, error_dot=np.array([-velocity]))
            acceleration = u[0]  # Assuming unit mass
            velocity += acceleration * dt
            current += velocity * dt

        # Should converge with damping
        assert abs(target - current) < 0.01


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
