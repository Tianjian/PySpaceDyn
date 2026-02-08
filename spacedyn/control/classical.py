"""Classical control algorithms."""

import numpy as np
from typing import Tuple, Optional, Callable
from scipy.linalg import solve_continuous_are


class PIDController:
    """PID controller.

    Computes control output u = Kp*e + Ki*integral(e) + Kd*de/dt

    Attributes:
        kp: Proportional gain
        ki: Integral gain
        kd: Derivative gain
        output_limits: Tuple of (min, max) output limits
    """

    def __init__(
        self,
        kp: float,
        ki: float = 0.0,
        kd: float = 0.0,
        output_limits: Optional[Tuple[float, float]] = None
    ):
        """Initialize PID controller.

        Args:
            kp: Proportional gain
            ki: Integral gain
            kd: Derivative gain
            output_limits: Optional output limits (min, max)
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limits = output_limits

        # State variables
        self.integral = 0.0
        self.prev_error = 0.0

    def reset(self):
        """Reset controller state."""
        self.integral = 0.0
        self.prev_error = 0.0

    def control(
        self,
        error: np.ndarray,
        error_dot: Optional[np.ndarray] = None,
        dt: Optional[float] = None
    ) -> np.ndarray:
        """Compute PID control output.

        Args:
            error: Error vector
            error_dot: Error derivative (optional, computed numerically if not provided)
            dt: Time step (used for numerical integration/differentiation)

        Returns:
            np.ndarray: Control output
        """
        # Proportional term
        p_term = self.kp * error

        # Integral term
        if dt is not None and self.ki != 0:
            self.integral += error * dt
        i_term = self.ki * self.integral

        # Derivative term
        if error_dot is not None:
            d_term = self.kd * error_dot
        elif dt is not None and self.kd != 0:
            d_term = self.kd * (error - self.prev_error) / dt
            self.prev_error = error.copy()
        else:
            d_term = np.zeros_like(error)

        # Total output
        output = p_term + i_term + d_term

        # Apply output limits
        if self.output_limits is not None:
            min_val, max_val = self.output_limits
            if output.ndim == 0:  # Scalar
                output = np.clip(output, min_val, max_val)
            else:  # Vector
                output = np.clip(output, min_val, max_val)

        return output


class PDController:
    """PD controller (PID without integral term).

    Attributes:
        kp: Proportional gain
        kd: Derivative gain
        output_limits: Tuple of (min, max) output limits
    """

    def __init__(
        self,
        kp: float,
        kd: float = 0.0,
        output_limits: Optional[Tuple[float, float]] = None
    ):
        """Initialize PD controller.

        Args:
            kp: Proportional gain
            kd: Derivative gain
            output_limits: Optional output limits (min, max)
        """
        self.pid = PIDController(kp, ki=0.0, kd=kd, output_limits=output_limits)

    def reset(self):
        """Reset controller state."""
        self.pid.reset()

    def control(
        self,
        error: np.ndarray,
        error_dot: Optional[np.ndarray] = None,
        dt: Optional[float] = None
    ) -> np.ndarray:
        """Compute PD control output.

        Args:
            error: Error vector
            error_dot: Error derivative (optional, computed numerically if not provided)
            dt: Time step (used for numerical differentiation)

        Returns:
            np.ndarray: Control output
        """
        return self.pid.control(error, error_dot, dt)


class LQRController:
    """Linear Quadratic Regulator.

    Solves the optimal control problem:
    minimize integral(x^T Q x + u^T R u) dt

    Attributes:
        A: State matrix
        B: Control matrix
        Q: State cost matrix
        R: Control cost matrix
        K: Feedback gain matrix
    """

    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray
    ):
        """Initialize LQR controller.

        Args:
            A: State matrix (n x n)
            B: Control matrix (n x m)
            Q: State cost matrix (n x n), must be positive semi-definite
            R: Control cost matrix (m x m), must be positive definite
        """
        self.A = A
        self.B = B
        self.Q = Q
        self.R = R

        # Solve Riccati equation
        self.P = self._solve_riccati()
        self.K = -np.linalg.inv(R) @ B.T @ self.P

    def _solve_riccati(self) -> np.ndarray:
        """Solve continuous-time algebraic Riccati equation.

        Returns:
            np.ndarray: Solution matrix P
        """
        return solve_continuous_are(self.A, self.B, self.Q, self.R)

    def control(
        self,
        state: np.ndarray,
        target_state: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Compute LQR control input.

        Args:
            state: Current state vector
            target_state: Target state (default: zero)

        Returns:
            np.ndarray: Control input
        """
        if target_state is not None:
            error = state - target_state
        else:
            error = state

        return self.K @ error

    def get_cost(self, state: np.ndarray) -> float:
        """Compute quadratic cost for given state.

        Args:
            state: State vector

        Returns:
            float: Cost x^T P x
        """
        return float(state.T @ self.P @ state)


class FeedforwardController:
    """Feedforward controller.

    Uses inverse dynamics or kinematics to compute feedforward control.

    Attributes:
        forward_model: Function that computes expected dynamics
    """

    def __init__(
        self,
        forward_model: Callable,
        use_inverse_dynamics: bool = False
    ):
        """Initialize feedforward controller.

        Args:
            forward_model: Function that computes system dynamics
            use_inverse_dynamics: Whether to use inverse dynamics
        """
        self.forward_model = forward_model
        self.use_inverse_dynamics = use_inverse_dynamics

    def control(
        self,
        state: np.ndarray,
        desired_acceleration: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Compute feedforward control input.

        Args:
            state: Current state
            desired_acceleration: Desired acceleration (if using inverse dynamics)

        Returns:
            np.ndarray: Feedforward control input
        """
        if self.use_inverse_dynamics and desired_acceleration is not None:
            # Compute inverse dynamics
            # This would need to be implemented based on the model
            pass

        # Basic feedforward based on model
        # Simplified version - would need proper implementation
        return np.zeros_like(state)


class CascadeController:
    """Cascade controller (e.g., outer position loop, inner velocity loop).

    Attributes:
        outer_controller: Outer loop controller
        inner_controller: Inner loop controller
    """

    def __init__(
        self,
        outer_controller,
        inner_controller
    ):
        """Initialize cascade controller.

        Args:
            outer_controller: Outer loop controller (e.g., position)
            inner_controller: Inner loop controller (e.g., velocity)
        """
        self.outer_controller = outer_controller
        self.inner_controller = inner_controller

    def reset(self):
        """Reset all controllers."""
        self.outer_controller.reset()
        self.inner_controller.reset()

    def control(
        self,
        outer_error: np.ndarray,
        inner_error: np.ndarray,
        dt: Optional[float] = None
    ) -> np.ndarray:
        """Compute cascade control output.

        Args:
            outer_error: Outer loop error
            inner_error: Inner loop error
            dt: Time step

        Returns:
            np.ndarray: Control output
        """
        # Outer loop generates reference for inner loop
        inner_reference = self.outer_controller.control(outer_error, dt=dt)

        # Inner loop tracks the reference
        inner_output = self.inner_controller.control(inner_error, dt=dt)

        return inner_output + inner_reference
