"""Attitude dynamics for spacecraft."""

import numpy as np
from typing import Tuple, Optional, Callable
from dataclasses import dataclass


@dataclass
class AttitudeState:
    """Spacecraft attitude state.

    Attributes:
        q: Attitude quaternion [qw, qx, qy, qz] (unit quaternion)
        omega: Angular velocity in body frame [rad/s]
        h: Angular momentum of reaction wheels [N*m*s]
    """
    q: np.ndarray
    omega: np.ndarray
    h: np.ndarray = None

    def __post_init__(self):
        if self.h is None:
            self.h = np.zeros(3)
        self.q = np.asarray(self.q)
        self.omega = np.asarray(self.omega)
        self.h = np.asarray(self.h)


class AttitudeDynamics:
    """Spacecraft attitude dynamics with momentum exchange devices."""

    @staticmethod
    def quaternion_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        """Multiply two quaternions.

        Args:
            q1: First quaternion [qw, qx, qy, qz]
            q2: Second quaternion [qw, qx, qy, qz]

        Returns:
            Product quaternion q1 * q2
        """
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2

        return np.array([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2
        ])

    @staticmethod
    def quaternion_conjugate(q: np.ndarray) -> np.ndarray:
        """Compute quaternion conjugate.

        Args:
            q: Quaternion [qw, qx, qy, qz]

        Returns:
            Conjugate quaternion
        """
        return np.array([q[0], -q[1], -q[2], -q[3]])

    @staticmethod
    def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
        """Convert quaternion to rotation matrix.

        Args:
            q: Quaternion [qw, qx, qy, qz]

        Returns:
            3x3 rotation matrix
        """
        w, x, y, z = q

        return np.array([
            [1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)],
            [2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
            [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)]
        ])

    @staticmethod
    def rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
        """Convert rotation matrix to quaternion.

        Args:
            R: 3x3 rotation matrix

        Returns:
            Quaternion [qw, qx, qy, qz]
        """
        trace = np.trace(R)

        if trace > 0:
            S = np.sqrt(trace + 1.0) * 2
            w = 0.25 * S
            x = (R[2,1] - R[1,2]) / S
            y = (R[0,2] - R[2,0]) / S
            z = (R[1,0] - R[0,1]) / S
        else:
            if R[0,0] > R[1,1] and R[0,0] > R[2,2]:
                S = np.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2]) * 2
                w = (R[2,1] - R[1,2]) / S
                x = 0.25 * S
                y = (R[0,1] + R[1,0]) / S
                z = (R[0,2] + R[2,0]) / S
            elif R[1,1] > R[2,2]:
                S = np.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2]) * 2
                w = (R[0,2] - R[2,0]) / S
                x = (R[0,1] + R[1,0]) / S
                y = 0.25 * S
                z = (R[1,2] + R[2,1]) / S
            else:
                S = np.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1]) * 2
                w = (R[1,0] - R[0,1]) / S
                x = (R[0,2] + R[2,0]) / S
                y = (R[1,2] + R[2,1]) / S
                z = 0.25 * S

        return np.array([w, x, y, z])

    @staticmethod
    def quaternion_derivative(q: np.ndarray, omega: np.ndarray) -> np.ndarray:
        """Compute quaternion derivative.

        dq/dt = 0.5 * q * omega (quaternion multiplication)

        Args:
            q: Quaternion [qw, qx, qy, qz]
            omega: Angular velocity vector [rad/s]

        Returns:
            Quaternion derivative [dq/dt]
        """
        # Form quaternion from angular velocity
        omega_quat = np.array([0, omega[0], omega[1], omega[2]])

        # dq/dt = 0.5 * q * omega
        return 0.5 * AttitudeDynamics.quaternion_multiply(q, omega_quat)

    @staticmethod
    def euler_dynamics(
        omega: np.ndarray,
        I: np.ndarray,
        torque: np.ndarray = None
    ) -> np.ndarray:
        """Euler's equations for rigid body rotation.

        I * d(omega)/dt + omega x (I * omega) = torque

        Args:
            omega: Angular velocity in body frame [rad/s]
            I: Moment of inertia matrix (3x3) [kg*m^2]
            torque: External torque [N*m]

        Returns:
            Angular acceleration [rad/s^2]
        """
        if torque is None:
            torque = np.zeros(3)

        # I * omega
        I_omega = I @ omega

        # omega x (I * omega)
        gyroscopic = np.cross(omega, I_omega)

        # Solve: I * alpha = torque - gyroscopic
        alpha = np.linalg.solve(I, torque - gyroscopic)

        return alpha

    @staticmethod
    def propagate(
        state: AttitudeState,
        dt: float,
        I: np.ndarray,
        torque: np.ndarray = None,
        control_torque: np.ndarray = None
    ) -> AttitudeState:
        """Propagate attitude dynamics using RK4 integration.

        Args:
            state: Current attitude state
            dt: Time step [s]
            I: Moment of inertia matrix [kg*m^2]
            torque: External torque [N*m]
            control_torque: Control torque [N*m]

        Returns:
            New attitude state
        """
        if torque is None:
            torque = np.zeros(3)
        if control_torque is None:
            control_torque = np.zeros(3)

        total_torque = torque + control_torque

        def derivatives(q, omega):
            q_dot = AttitudeDynamics.quaternion_derivative(q, omega)
            omega_dot = AttitudeDynamics.euler_dynamics(omega, I, total_torque)
            return q_dot, omega_dot

        # RK4 integration
        q = state.q
        omega = state.omega

        k1_q, k1_omega = derivatives(q, omega)
        k2_q, k2_omega = derivatives(q + 0.5*dt*k1_q, omega + 0.5*dt*k1_omega)
        k3_q, k3_omega = derivatives(q + 0.5*dt*k2_q, omega + 0.5*dt*k2_omega)
        k4_q, k4_omega = derivatives(q + dt*k3_q, omega + dt*k3_omega)

        q_new = q + (dt/6.0) * (k1_q + 2*k2_q + 2*k3_q + k4_q)
        omega_new = omega + (dt/6.0) * (k1_omega + 2*k2_omega + 2*k3_omega + k4_omega)

        # Normalize quaternion
        q_new = q_new / np.linalg.norm(q_new)

        return AttitudeState(q_new, omega_new, state.h)

    @staticmethod
    def reaction_wheel_dynamics(
        state: AttitudeState,
        dt: float,
        I_sc: np.ndarray,
        I_wheels: np.ndarray,
        wheel_torques: np.ndarray,
        external_torque: np.ndarray = None
    ) -> AttitudeState:
        """Propagate attitude dynamics with reaction wheels.

        Args:
            state: Current attitude state
            dt: Time step [s]
            I_sc: Spacecraft moment of inertia matrix [kg*m^2]
            I_wheels: Diagonal matrix of wheel inertias [kg*m^2]
            wheel_torques: Torques applied to wheels [N*m]
            external_torque: External torque on spacecraft [N*m]

        Returns:
            New attitude state
        """
        if external_torque is None:
            external_torque = np.zeros(3)

        # Reaction torques on spacecraft (opposite to wheel torques)
        reaction_torque = -wheel_torques

        # Propagate wheel angular momentum
        h_new = state.h + wheel_torques * dt

        # Gyroscopic torque from wheels
        gyroscopic_wheel = np.cross(state.omega, h_new)

        # Total torque on spacecraft
        total_torque = external_torque + reaction_torque + gyroscopic_wheel

        # Propagate attitude
        new_state = AttitudeDynamics.propagate(
            AttitudeState(state.q, state.omega, h_new),
            dt,
            I_sc,
            total_torque
        )

        return new_state

    @staticmethod
    def momentum_management(
        h: np.ndarray,
        h_max: float = 10.0,
        torque_mag: float = 0.1,
        threshold: float = 0.8
    ) -> np.ndarray:
        """Compute desaturation torques for momentum management.

        Args:
            h: Current wheel angular momentum [N*m*s]
            h_max: Maximum wheel momentum [N*m*s]
            torque_mag: Desaturation torque magnitude [N*m]
            threshold: Fraction of max momentum before desaturation

        Returns:
            Desaturation torque [N*m]
        """
        h_mag = np.linalg.norm(h)

        if h_mag < threshold * h_max:
            return np.zeros(3)

        # Apply torque opposite to momentum vector
        desat_torque = -torque_mag * h / h_mag

        return desat_torque

    @staticmethod
    def gravity_gradient_torque(
        r: np.ndarray,
        I: np.ndarray,
        mu: float = 3.986004418e14
    ) -> np.ndarray:
        """Compute gravity gradient torque.

        Args:
            r: Position vector in body frame [m]
            I: Moment of inertia matrix [kg*m^2]
            mu: Gravitational parameter [m^3/s^2]

        Returns:
            Gravity gradient torque [N*m]
        """
        r_mag = np.linalg.norm(r)

        # Gravity gradient torque: tau = 3*mu/r^3 * r x (I * r)
        torque = 3 * mu / r_mag**5 * np.cross(r, I @ r)

        return torque

    @staticmethod
    def magnetic_torque(
        B: np.ndarray,
        m: np.ndarray
    ) -> np.ndarray:
        """Compute magnetic torque from magnetic moment.

        Args:
            B: Magnetic field vector in body frame [T]
            m: Magnetic dipole moment [A*m^2]

        Returns:
            Magnetic torque [N*m]
        """
        return np.cross(m, B)

    @staticmethod
    def aerodynamic_torque(
        v: np.ndarray,
        r_cm: np.ndarray,
        area: float,
        Cp: float = 2.2,
        rho: float = None,
        altitude: float = 400e3
    ) -> np.ndarray:
        """Compute aerodynamic torque.

        Args:
            v: Velocity vector in body frame [m/s]
            r_cm: Center of pressure offset from center of mass [m]
            area: Cross-sectional area [m^2]
            Cp: Pressure coefficient
            rho: Atmospheric density [kg/m^3]
            altitude: Altitude if rho not specified [m]

        Returns:
            Aerodynamic torque [N*m]
        """
        # Simple exponential atmosphere if density not specified
        if rho is None:
            scale_height = 8500.0
            rho0 = 1.225
            rho = rho0 * np.exp(-altitude / scale_height)

        v_mag = np.linalg.norm(v)
        if v_mag == 0:
            return np.zeros(3)

        # Aerodynamic force
        F_aero = -0.5 * rho * v_mag**2 * Cp * area * (v / v_mag)

        # Torque about center of mass
        torque = np.cross(r_cm, F_aero)

        return torque

    @staticmethod
    def quaternion_to_euler(q: np.ndarray) -> Tuple[float, float, float]:
        """Convert quaternion to Euler angles (roll, pitch, yaw).

        Args:
            q: Quaternion [qw, qx, qy, qz]

        Returns:
            Tuple of (roll, pitch, yaw) in radians
        """
        w, x, y, z = q

        # Roll (x-axis rotation)
        roll = np.arctan2(2*(w*x + y*z), 1 - 2*(x**2 + y**2))

        # Pitch (y-axis rotation)
        sin_pitch = 2*(w*y - z*x)
        sin_pitch = np.clip(sin_pitch, -1.0, 1.0)
        pitch = np.arcsin(sin_pitch)

        # Yaw (z-axis rotation)
        yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y**2 + z**2))

        return roll, pitch, yaw

    @staticmethod
    def euler_to_quaternion(
        roll: float,
        pitch: float,
        yaw: float
    ) -> np.ndarray:
        """Convert Euler angles to quaternion.

        Args:
            roll: Roll angle [rad]
            pitch: Pitch angle [rad]
            yaw: Yaw angle [rad]

        Returns:
            Quaternion [qw, qx, qy, qz]
        """
        cr = np.cos(roll / 2)
        sr = np.sin(roll / 2)
        cp = np.cos(pitch / 2)
        sp = np.sin(pitch / 2)
        cy = np.cos(yaw / 2)
        sy = np.sin(yaw / 2)

        qw = cr * cp * cy + sr * sp * sy
        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy

        return np.array([qw, qx, qy, qz])
