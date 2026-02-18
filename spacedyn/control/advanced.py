"""Advanced control algorithms.

Includes adaptive control, robust control, and model predictive control.
"""

import numpy as np
from typing import Tuple, Optional
import warnings


class AdaptiveController:
    """Model Reference Adaptive Controller (MRAC).

    Implements adaptive control to handle model uncertainties and parameter variations.

    Attributes:
        reference_model: Desired closed-loop reference model
        adaptation_rate: Rate of parameter adaptation (gamma)
        initial_params: Initial parameter estimates
    """

    def __init__(
        self,
        reference_model: Tuple[np.ndarray, np.ndarray, np.ndarray],
        adaptation_rate: float = 1.0,
        initial_params: Optional[np.ndarray] = None
    ):
        """Initialize adaptive controller.

        Args:
            reference_model: Tuple (Am, Bm, Cm) for reference model dx/dt = Am*x + Bm*r, y = Cm*x
            adaptation_rate: Adaptation rate (gamma) for parameter update
            initial_params: Initial parameter estimates (theta_hat)
        """
        self.Am, self.Bm, self.Cm = reference_model
        self.gamma = adaptation_rate

        # Parameter dimensions
        self.n_states = self.Am.shape[0]
        self.n_inputs = self.Bm.shape[1]
        self.n_outputs = self.Cm.shape[0]

        # Adaptive parameters
        if initial_params is not None:
            self.theta_hat = initial_params.copy()
        else:
            # Initialize to zero or nominal values
            self.theta_hat = np.zeros(self.n_inputs * self.n_states + self.n_inputs)

        # State estimation
        self.x_hat = np.zeros(self.n_states)

        # Reference model state
        self.xm = np.zeros(self.n_states)

    def reset(self):
        """Reset controller and reference model states."""
        self.x_hat = np.zeros(self.n_states)
        self.xm = np.zeros(self.n_states)

    def control(
        self,
        reference: np.ndarray,
        state: np.ndarray,
        dt: float
    ) -> np.ndarray:
        """Compute adaptive control input.

        Args:
            reference: Reference signal (desired output)
            state: Current system state
            dt: Time step

        Returns:
            np.ndarray: Control input
        """
        # Update reference model state
        # dxm/dt = Am*xm + Bm*r
        self.xm += (self.Am @ self.xm + self.Bm @ reference) * dt

        # Compute tracking error
        # e = xm - x
        e = self.xm - state

        # Adaptive parameter update (MIT rule)
        # d(theta_hat)/dt = -gamma * e * phi
        # where phi is the regressor vector
        phi = np.concatenate([state, reference])
        d_theta = -self.gamma * np.outer(e, phi)
        self.theta_hat += d_theta.flatten() * dt

        # Compute control input using adaptive parameters
        # u = theta_hat^T * phi
        u = np.dot(self.theta_hat, phi)

        if u.ndim == 0:
            u = np.array([u])

        return u

    def get_tracking_error(self, state: np.ndarray) -> np.ndarray:
        """Get current tracking error.

        Args:
            state: Current system state

        Returns:
            np.ndarray: Tracking error (reference model state - actual state)
        """
        return self.xm - state


class RobustController:
    """Robust controller using sliding mode control.

    Provides robustness to model uncertainties and disturbances.

    Attributes:
        gain_matrix: Sliding surface gain matrix
        reaching_law_gain: Gain for reaching law
        boundary_layer_width: Width of boundary layer for chattering reduction
    """

    def __init__(
        self,
        gain_matrix: np.ndarray,
        reaching_law_gain: float = 1.0,
        boundary_layer_width: float = 0.01
    ):
        """Initialize robust controller.

        Args:
            gain_matrix: Sliding surface matrix C (s = C*e)
            reaching_law_gain: Gain for reaching law K
            boundary_layer_width: Width of boundary layer sigma
        """
        self.C = np.atleast_2d(gain_matrix)
        self.K = reaching_law_gain
        self.sigma = boundary_layer_width

        # State dimensions
        if self.C.ndim == 1:
            self.n_states = self.C.shape[0]
        else:
            self.n_states = self.C.shape[1]

    def sliding_surface(self, error: np.ndarray, error_dot: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute sliding surface.

        Args:
            error: Tracking error
            error_dot: Error derivative (optional, computed numerically if not provided)

        Returns:
            np.ndarray: Sliding surface s = C*e
        """
        return self.C @ error

    def control(
        self,
        error: np.ndarray,
        error_dot: Optional[np.ndarray] = None,
        dt: Optional[float] = None,
        disturbance_estimate: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Compute sliding mode control input.

        Args:
            error: Tracking error
            error_dot: Error derivative
            dt: Time step (for numerical differentiation)
            disturbance_estimate: Estimated disturbance (optional)

        Returns:
            np.ndarray: Control input
        """
        # Compute sliding surface
        s = self.sliding_surface(error, error_dot)

        # Discontinuous control with boundary layer (for chattering reduction)
        # u = -K * sat(s/sigma)
        if self.sigma > 0:
            sat = np.clip(s / self.sigma, -1.0, 1.0)
        else:
            sat = np.sign(s)

        u_discontinuous = -self.K * sat

        # Add disturbance compensation if available
        if disturbance_estimate is not None:
            u_discontinuous -= disturbance_estimate

        return u_discontinuous


class HInfinityController:
    """H-infinity robust controller.

    Provides guaranteed performance bounds for uncertain systems.

    Attributes:
        system_matrices: System (A, B, C, D) matrices
        performance_weight: Weight on H-infinity norm
        gamma_target: Target H-infinity norm bound
    """

    def __init__(
        self,
        system_matrices: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        performance_weight: float = 1.0,
        gamma_target: float = 1.0
    ):
        """Initialize H-infinity controller.

        Args:
            system_matrices: Tuple (A, B, C, D) for system
            performance_weight: Weight on performance
            gamma_target: Target H-infinity bound
        """
        self.A, self.B, self.C, self.D = system_matrices
        self.W = performance_weight
        self.gamma = gamma_target

        # Dimensions
        self.n_states = self.A.shape[0]
        self.n_inputs = self.B.shape[1]
        self.n_outputs = self.C.shape[0]

        # Compute H-infinity controller (simplified)
        self._compute_controller()

    def _compute_controller(self):
        """Compute H-infinity controller using game theory approach.

        Note: This is a simplified implementation. Full H-infinity synthesis
        requires solving two Riccati equations and is more complex.
        """
        # Simplified LQR-like solution for demonstration
        # In practice, use proper H-infinity synthesis
        try:
            from scipy.linalg import solve_continuous_are

            # Weight matrices
            Q = self.W * np.eye(self.n_states)
            R = np.eye(self.n_inputs)

            # Solve Riccati equation
            P = solve_continuous_are(self.A, self.B, Q, R)

            # Compute feedback gain
            self.K = -np.linalg.inv(R) @ self.B.T @ P
        except Exception as e:
            warnings.warn(f"H-infinity synthesis failed: {e}. Using LQR fallback.")
            self.K = np.zeros((self.n_inputs, self.n_states))

    def control(self, state: np.ndarray) -> np.ndarray:
        """Compute H-infinity control input.

        Args:
            state: Current state

        Returns:
            np.ndarray: Control input
        """
        return self.K @ state


class MPCController:
    """Model Predictive Controller.

    Solves constrained optimization problem for finite prediction horizon.

    Attributes:
        system_matrices: System (A, B) matrices
        prediction_horizon: Number of prediction steps (N)
        control_horizon: Number of control steps (M)
        state_cost: State cost matrix (Q)
        control_cost: Control cost matrix (R)
        state_constraints: State constraints [min, max]
        control_constraints: Control constraints [min, max]
    """

    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        prediction_horizon: int = 10,
        control_horizon: Optional[int] = None,
        state_cost: Optional[np.ndarray] = None,
        control_cost: Optional[np.ndarray] = None,
        state_constraints: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        control_constraints: Optional[Tuple[np.ndarray, np.ndarray]] = None
    ):
        """Initialize MPC controller.

        Args:
            A: State matrix for discrete-time system
            B: Control matrix for discrete-time system
            prediction_horizon: Prediction horizon N
            control_horizon: Control horizon M (default: N)
            state_cost: State cost matrix Q
            control_cost: Control cost matrix R
            state_constraints: Tuple (x_min, x_max)
            control_constraints: Tuple (u_min, u_max)
        """
        self.A = A
        self.B = B
        self.N = prediction_horizon
        self.M = control_horizon if control_horizon is not None else prediction_horizon

        # Dimensions
        self.n_states = self.A.shape[0]
        self.n_inputs = self.B.shape[1]

        # Cost matrices
        self.Q = state_cost if state_cost is not None else np.eye(self.n_states)
        self.R = control_cost if control_cost is not None else np.eye(self.n_inputs)

        # Constraints
        self.x_min, self.x_max = state_constraints if state_constraints else (None, None)
        self.u_min, self.u_max = control_constraints if control_constraints else (None, None)

        # Build prediction matrices
        self._build_prediction_matrices()

    def _build_prediction_matrices(self):
        """Build prediction matrices for efficient MPC formulation.

        Constructs:
        - Psi: Matrix for state prediction x = Psi*x0 + Theta*u
        - Theta: Matrix for control input influence
        """
        # Build Psi (state prediction matrix)
        self.Psi = np.zeros((self.N * self.n_states, self.n_states))
        A_pow = np.eye(self.n_states)

        for i in range(self.N):
            self.Psi[i*self.n_states:(i+1)*self.n_states, :] = A_pow
            A_pow = self.A @ A_pow

        # Build Theta (control influence matrix)
        self.Theta = np.zeros((self.N * self.n_states, self.M * self.n_inputs))

        for i in range(self.N):
            for j in range(min(i+1, self.M)):
                # Compute A^(i-j) * B
                if i == j:
                    A_pow = np.eye(self.n_states)
                else:
                    A_pow = np.linalg.matrix_power(self.A, i-j)

                self.Theta[i*self.n_states:(i+1)*self.n_states,
                          j*self.n_inputs:(j+1)*self.n_inputs] = A_pow @ self.B

    def control(
        self,
        state: np.ndarray,
        reference: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Compute MPC control input.

        Solves:
        minimize sum(x^T*Q*x + u^T*R*u)
        subject to dynamics and constraints

        Args:
            state: Current state
            reference: Desired reference trajectory (optional)

        Returns:
            np.ndarray: First control input in sequence
        """
        try:
            import cvxpy as cp
        except ImportError:
            warnings.warn("cvxpy not available. Using LQR fallback.")
            return self._lqr_fallback(state)

        # Define optimization variables
        U = cp.Variable(self.M * self.n_inputs)

        # Compute predicted state
        X = self.Psi @ state + self.Theta @ U

        # Cost function
        if reference is not None:
            # Reference tracking
            Ref = np.tile(reference, self.N)
            cost = cp.quad_form(X - Ref, cp.kron(np.eye(self.N), self.Q))
        else:
            # Regulation
            cost = cp.quad_form(X, cp.kron(np.eye(self.N), self.Q))

        cost += cp.quad_form(U, cp.kron(np.eye(self.M), self.R))

        # Constraints
        constraints = []

        # Control constraints
        if self.u_min is not None:
            constraints.append(U >= np.tile(self.u_min, self.M))
        if self.u_max is not None:
            constraints.append(U <= np.tile(self.u_max, self.M))

        # State constraints
        if self.x_min is not None:
            constraints.append(X >= np.tile(self.x_min, self.N))
        if self.x_max is not None:
            constraints.append(X <= np.tile(self.x_max, self.N))

        # Solve optimization
        prob = cp.Problem(cp.Minimize(cost), constraints)
        prob.solve(solver=cp.OSQP, verbose=False)

        if prob.status != cp.OPTIMAL:
            warnings.warn(f"MPC solve failed: {prob.status}. Using LQR fallback.")
            return self._lqr_fallback(state)

        # Return first control input
        u_optimal = U.value[:self.n_inputs]
        return u_optimal

    def _lqr_fallback(self, state: np.ndarray) -> np.ndarray:
        """Fallback to LQR control if optimization fails.

        Args:
            state: Current state

        Returns:
            np.ndarray: LQR control input
        """
        try:
            from scipy.linalg import solve_continuous_are

            # Solve continuous-time Riccati
            P = solve_continuous_are(self.A, self.B, self.Q, self.R)
            K = -np.linalg.inv(self.R) @ self.B.T @ P

            return K @ state
        except Exception:
            warnings.warn("LQR fallback failed. Using zero control.")
            return np.zeros(self.n_inputs)

    def set_prediction_horizon(self, horizon: int):
        """Update prediction horizon and rebuild matrices.

        Args:
            horizon: New prediction horizon
        """
        self.N = horizon
        self._build_prediction_matrices()

    def set_control_horizon(self, horizon: int):
        """Update control horizon and rebuild matrices.

        Args:
            horizon: New control horizon
        """
        self.M = horizon
        self._build_prediction_matrices()


class GainScheduledController:
    """Gain-scheduled controller for varying operating conditions.

    Adjusts controller gains based on scheduling variables.

    Attributes:
        scheduling_points: List of scheduling points
        controller_gains: List of controller gains at each point
    """

    def __init__(
        self,
        scheduling_points: list,
        controller_gains: list
    ):
        """Initialize gain-scheduled controller.

        Args:
            scheduling_points: List of scheduling parameter values
            controller_gains: List of gain matrices at each point
        """
        self.scheduling_points = np.array(scheduling_points)
        self.controller_gains = controller_gains

        # Interpolation function
        self.n_points = len(scheduling_points)

    def get_gain(self, scheduling_var: float) -> np.ndarray:
        """Interpolate controller gain based on scheduling variable.

        Args:
            scheduling_var: Current scheduling variable value

        Returns:
            np.ndarray: Interpolated gain matrix
        """
        # Check bounds
        if scheduling_var <= self.scheduling_points[0]:
            return self.controller_gains[0]
        if scheduling_var >= self.scheduling_points[-1]:
            return self.controller_gains[-1]

        # Find interval
        for i in range(self.n_points - 1):
            if self.scheduling_points[i] <= scheduling_var <= self.scheduling_points[i+1]:
                # Linear interpolation
                alpha = (scheduling_var - self.scheduling_points[i]) / \
                       (self.scheduling_points[i+1] - self.scheduling_points[i])
                return (1 - alpha) * self.controller_gains[i] + alpha * self.controller_gains[i+1]

        return self.controller_gains[-1]

    def control(self, state: np.ndarray, scheduling_var: float) -> np.ndarray:
        """Compute gain-scheduled control input.

        Args:
            state: Current state
            scheduling_var: Scheduling variable

        Returns:
            np.ndarray: Control input
        """
        K = self.get_gain(scheduling_var)
        return K @ state
