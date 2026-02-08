"""Dynamics calculations."""

import numpy as np
from typing import Tuple
from spacedyn.models import ModelParameters, SpaceDynState
from .transformations import CoordinateTransforms
from .kinematics import Kinematics
from .utils import cross, tilde


class Dynamics:
    """Dynamics calculations for multi-body systems.

    This class provides static methods for computing inertia matrices,
    forward dynamics, inverse dynamics, and numerical integration.
    """

    @staticmethod
    def calc_hh(lp: ModelParameters, sv: SpaceDynState) -> np.ndarray:
        """Compute inertia matrix HH.

        The inertia matrix relates generalized forces to accelerations:
        HH * qdd = Force

        Args:
            lp: ModelParameters containing model information
            sv: SpaceDynState containing current configuration

        Returns:
            np.ndarray: (6 + num_q) x (6 + num_q) inertia matrix
        """
        num_q = lp.num_q

        # Initialize inertia matrix
        HH = np.zeros((6 + num_q, 6 + num_q))

        # Base inertia contribution
        m0 = lp.base_params.mass
        I0 = lp.base_params.inertia
        A0 = sv.base_orientation

        # Base inertia in inertial frame
        I0_I = A0 @ I0 @ A0.T

        # Set base diagonal blocks
        HH[0:3, 0:3] = m0 * np.eye(3)
        HH[3:6, 3:6] = I0_I

        # Link contributions and coupling
        for i in range(num_q):
            # Get link parameters
            mi = lp.link_params[i].mass
            Ii = lp.link_params[i].inertia
            ci = lp.link_params[i].center_of_mass

            # Link transformation matrix
            A_i = sv.transform_matrices[i]
            Ii_I = A_i @ Ii @ A_i.T

            # Link position
            Ri = sv.link_positions[i]
            R0 = sv.base_position

            # Relative position
            Ri0 = Ri - R0

            # Skew-symmetric matrix for cross product
            Ri0_tilde = tilde(Ri0)

            # Compute inertia contributions
            # Coupling between base and link i
            HH[0:3, 6 + i] = mi * Ri0
            # Angular coupling term - simplified
            HH[3:6, 6 + i] = cross(Ri0, mi * Ri0)

            # Link i inertia
            HH[6 + i, 0:3] = HH[0:3, 6 + i]
            HH[6 + i, 3:6] = HH[3:6, 6 + i]

            # Link i self-inertia (simplified - diagonal term only)
            HH[6 + i, 6 + i] = mi * np.dot(Ri0, Ri0) + np.trace(Ii_I)

        # Compute coupling between links
        for i in range(num_q):
            for j in range(i + 1, num_q):
                mi = lp.link_params[i].mass
                mj = lp.link_params[j].mass
                Ri = sv.link_positions[i]
                Rj = sv.link_positions[j]
                R0 = sv.base_position

                # Relative positions
                Ri0 = Ri - R0
                Rj0 = Rj - R0

                # Coupling term
                HH[6 + i, 6 + j] = mi * np.dot(Ri0, Rj0)
                HH[6 + j, 6 + i] = HH[6 + i, 6 + j]

        return HH

    @staticmethod
    def r_ne(lp: ModelParameters, sv: SpaceDynState) -> Tuple[np.ndarray, ...]:
        """Recursive Newton-Euler (RNE) inverse dynamics.

        Computes required forces/torques given accelerations.

        Args:
            lp: ModelParameters containing model information
            sv: SpaceDynState containing positions, velocities, and accelerations

        Returns:
            Tuple: (F0, T0, tau)
                F0: Base force [N]
                T0: Base torque [N*m]
                tau: Joint torques [N*m]
        """
        num_q = lp.num_q
        BB = lp.connectivity
        J_type = lp.J_type
        cc = lp.cc
        c0 = lp.c0
        Ez = np.array([0, 0, 1])

        # Get current state
        v0 = sv.base_velocity
        w0 = sv.base_angular_velocity
        vd0 = sv.vd0
        wd0 = sv.wd0
        q = sv.joint_angles
        qd = sv.joint_velocities
        qdd = sv.joint_accelerations
        Fe = sv.external_forces
        Te = sv.external_torques

        # Forward pass: compute velocities and accelerations
        # (This is simplified - full RNE would be more complex)

        # Initialize joint torques
        tau = np.zeros(num_q)

        # Backward pass: compute forces and torques
        # Base force and torque
        F0 = sv.base_force
        T0 = sv.base_torque

        # For each link (in reverse order)
        for i in range(num_q - 1, -1, -1):
            mi = lp.link_params[i].mass
            Ii = lp.link_params[i].inertia

            vi = sv.link_velocities[i]
            wi = sv.link_angular_velocities[i]

            # Link acceleration (simplified)
            # In full RNE, this would be computed from forward pass
            vi_dot = np.zeros(3)
            wi_dot = np.zeros(3)

            # Compute force and torque required for this link
            fi = mi * vi_dot - cross(wi_dot, Ii @ wi) - Fe[i]
            ni = Ii @ wi_dot + cross(wi, Ii @ wi) - Te[i]

            # Compute joint torque
            if J_type[i] == 'R':
                tau[i] = np.dot(Ez, sv.transform_matrices[i].T @ ni)
            else:  # Prismatic
                tau[i] = np.dot(Ez, sv.transform_matrices[i].T @ fi)

        return F0, T0, tau

    @staticmethod
    def f_dyn(
        lp: ModelParameters,
        sv: SpaceDynState,
        gravity: np.ndarray = np.array([0.0, 0.0, 0.0])
    ) -> SpaceDynState:
        """Forward dynamics - compute accelerations from forces.

        Solves: HH * [vd0, wd0, qdd]^T = Force - Force0 + Force_ex

        Args:
            lp: ModelParameters containing model information
            sv: SpaceDynState containing current state and applied forces/torques
            gravity: Gravity vector [m/s^2] (default: zero for space applications)

        Returns:
            SpaceDynState: Updated state with computed accelerations
        """
        # Step 1: Compute coordinate transformations
        sv = CoordinateTransforms.calc_aa(lp, sv)

        # Step 2: Compute positions
        sv = Kinematics.calc_pos(lp, sv)

        # Step 3: Compute velocities
        sv = Kinematics.calc_vel(lp, sv)

        # Step 4: Compute inertia matrix
        HH = Dynamics.calc_hh(lp, sv)

        num_q = lp.num_q

        # Step 5: Compute Force0 (velocity-dependent terms)
        # Use zero accelerations and external forces
        vd0_orig = sv.vd0.copy()
        wd0_orig = sv.wd0.copy()
        qdd_orig = sv.joint_accelerations.copy()

        sv.vd0 = np.zeros(3)
        sv.wd0 = np.zeros(3)
        sv.joint_accelerations = np.zeros(num_q)

        Fe_orig = [f.copy() for f in sv.external_forces]
        Te_orig = [t.copy() for t in sv.external_torques]
        sv.external_forces = [np.zeros(3) for _ in range(num_q)]
        sv.external_torques = [np.zeros(3) for _ in range(num_q)]

        F0, T0, tau0 = Dynamics.r_ne(lp, sv)
        Force0 = np.concatenate([F0, T0, tau0])

        # Restore original values
        sv.vd0 = vd0_orig
        sv.wd0 = wd0_orig
        sv.joint_accelerations = qdd_orig
        sv.external_forces = Fe_orig
        sv.external_torques = Te_orig

        # Step 6: Compute applied forces
        Force = np.zeros(6 + num_q)
        Force[0:3] = sv.base_force + lp.base_params.mass * gravity
        Force[3:6] = sv.base_torque
        if num_q > 0:
            Force[6:] = sv.joint_torques

        # Step 7: Compute external forces on end effectors
        Force_ex = np.zeros(6 + num_q)

        for i in range(num_q):
            if i in lp.end_effectors:
                # Simplified - would need proper Jacobian computation
                Fe_i = sv.external_forces[i] if i < len(sv.external_forces) else np.zeros(3)
                Te_i = sv.external_torques[i] if i < len(sv.external_torques) else np.zeros(3)

                # Transform to base frame
                if i < len(sv.transform_matrices):
                    A_i = sv.transform_matrices[i]
                    Force_ex[0:3] += A_i @ Fe_i
                    Force_ex[3:6] += A_i @ Te_i

        # Step 8: Solve for accelerations
        net_force = Force - Force0 + Force_ex

        # Add gravity terms
        net_force[0:3] += lp.base_params.mass * gravity

        try:
            Acc = np.linalg.solve(HH, net_force)
        except np.linalg.LinAlgError:
            # Singular matrix - use pseudo-inverse
            Acc = np.linalg.pinv(HH) @ net_force

        # Step 9: Store accelerations
        sv.vd0 = Acc[0:3]
        sv.wd0 = Acc[3:6]
        if num_q > 0:
            sv.joint_accelerations = Acc[6:]

        return sv

    @staticmethod
    def int_eu(sv: SpaceDynState, dt: float) -> SpaceDynState:
        """Euler integration.

        Simple forward Euler integration for state propagation.

        Args:
            sv: SpaceDynState containing current state and accelerations
            dt: Time step [s]

        Returns:
            SpaceDynState: Updated state
        """
        # Integrate velocities
        sv.base_velocity += sv.vd0 * dt
        sv.base_angular_velocity += sv.wd0 * dt
        sv.joint_velocities += sv.joint_accelerations * dt

        # Integrate positions
        sv.base_position += sv.base_velocity * dt
        sv.joint_angles += sv.joint_velocities * dt

        # Integrate quaternion using angular velocity
        from spacedyn.dynamics.transformations import CoordinateTransforms
        dqdt = CoordinateTransforms.w2dQtn(sv.base_quaternion, sv.base_angular_velocity)
        sv.base_quaternion += dqdt * dt
        sv.base_quaternion = CoordinateTransforms.normalize_quaternion(sv.base_quaternion)

        # Update orientation matrix
        sv.base_orientation = CoordinateTransforms.qtn2dc(sv.base_quaternion)

        return sv

    @staticmethod
    def int_sr(
        lp: ModelParameters,
        sv: SpaceDynState,
        dt: float,
        gravity: np.ndarray = np.array([0.0, 0.0, 0.0])
    ) -> SpaceDynState:
        """Fourth-order Runge-Kutta integration.

        Args:
            lp: ModelParameters containing model information
            sv: SpaceDynState containing current state
            dt: Time step [s]
            gravity: Gravity vector [m/s^2]

        Returns:
            SpaceDynState: Updated state
        """
        # Store initial state
        q0 = sv.joint_angles.copy()
        qd0 = sv.joint_velocities.copy()
        R0 = sv.base_position.copy()
        Q0 = sv.base_quaternion.copy()
        v0 = sv.base_velocity.copy()
        w0 = sv.base_angular_velocity.copy()

        # k1
        sv1 = sv.copy()
        sv1 = Dynamics.f_dyn(lp, sv1, gravity)
        k1_qd = sv1.joint_velocities.copy()
        k1_qdd = sv1.joint_accelerations.copy()
        k1_vd = sv1.vd0.copy()
        k1_wd = sv1.wd0.copy()

        from spacedyn.dynamics.transformations import CoordinateTransforms
        k1_dQ = CoordinateTransforms.w2dQtn(Q0, w0)

        # k2
        sv2 = sv.copy()
        sv2.joint_angles = q0 + 0.5 * k1_qd * dt
        sv2.joint_velocities = qd0 + 0.5 * k1_qdd * dt
        sv2.base_position = R0 + 0.5 * v0 * dt
        sv2.base_quaternion = CoordinateTransforms.normalize_quaternion(
            Q0 + 0.5 * k1_dQ * dt
        )
        sv2.base_velocity = v0 + 0.5 * k1_vd * dt
        sv2.base_angular_velocity = w0 + 0.5 * k1_wd * dt
        sv2.base_orientation = CoordinateTransforms.qtn2dc(sv2.base_quaternion)
        sv2 = Dynamics.f_dyn(lp, sv2, gravity)
        k2_qd = sv2.joint_velocities.copy()
        k2_qdd = sv2.joint_accelerations.copy()
        k2_vd = sv2.vd0.copy()
        k2_wd = sv2.wd0.copy()

        k2_dQ = CoordinateTransforms.w2dQtn(sv2.base_quaternion, sv2.base_angular_velocity)

        # k3
        sv3 = sv.copy()
        sv3.joint_angles = q0 + 0.5 * k2_qd * dt
        sv3.joint_velocities = qd0 + 0.5 * k2_qdd * dt
        sv3.base_position = R0 + 0.5 * sv2.base_velocity * dt
        sv3.base_quaternion = CoordinateTransforms.normalize_quaternion(
            Q0 + 0.5 * k2_dQ * dt
        )
        sv3.base_velocity = v0 + 0.5 * k2_vd * dt
        sv3.base_angular_velocity = w0 + 0.5 * k2_wd * dt
        sv3.base_orientation = CoordinateTransforms.qtn2dc(sv3.base_quaternion)
        sv3 = Dynamics.f_dyn(lp, sv3, gravity)
        k3_qd = sv3.joint_velocities.copy()
        k3_qdd = sv3.joint_accelerations.copy()
        k3_vd = sv3.vd0.copy()
        k3_wd = sv3.wd0.copy()

        k3_dQ = CoordinateTransforms.w2dQtn(sv3.base_quaternion, sv3.base_angular_velocity)

        # k4
        sv4 = sv.copy()
        sv4.joint_angles = q0 + k3_qd * dt
        sv4.joint_velocities = qd0 + k3_qdd * dt
        sv4.base_position = R0 + sv3.base_velocity * dt
        sv4.base_quaternion = CoordinateTransforms.normalize_quaternion(
            Q0 + k3_dQ * dt
        )
        sv4.base_velocity = v0 + k3_vd * dt
        sv4.base_angular_velocity = w0 + k3_wd * dt
        sv4.base_orientation = CoordinateTransforms.qtn2dc(sv4.base_quaternion)
        sv4 = Dynamics.f_dyn(lp, sv4, gravity)
        k4_qd = sv4.joint_velocities.copy()
        k4_qdd = sv4.joint_accelerations.copy()
        k4_vd = sv4.vd0.copy()
        k4_wd = sv4.wd0.copy()
        k4_dQ = CoordinateTransforms.w2dQtn(sv4.base_quaternion, sv4.base_angular_velocity)

        # Update state
        sv.joint_angles = q0 + (dt / 6.0) * (k1_qd + 2*k2_qd + 2*k3_qd + k4_qd)
        sv.joint_velocities = qd0 + (dt / 6.0) * (k1_qdd + 2*k2_qdd + 2*k3_qdd + k4_qdd)
        sv.base_position = R0 + (dt / 6.0) * (v0 + 2*sv2.base_velocity +
                                                2*sv3.base_velocity + sv4.base_velocity)
        sv.base_velocity = v0 + (dt / 6.0) * (k1_vd + 2*k2_vd + 2*k3_vd + k4_vd)
        sv.base_angular_velocity = w0 + (dt / 6.0) * (k1_wd + 2*k2_wd + 2*k3_wd + k4_wd)

        # Update quaternion
        dQ_final = (dt / 6.0) * (k1_dQ + 2*k2_dQ + 2*k3_dQ + k4_dQ)
        sv.base_quaternion = CoordinateTransforms.normalize_quaternion(
            Q0 + dQ_final
        )
        sv.base_orientation = CoordinateTransforms.qtn2dc(sv.base_quaternion)

        # Recompute accelerations
        sv = Dynamics.f_dyn(lp, sv, gravity)

        return sv

    @staticmethod
    def f_dyn_rk(
        lp: ModelParameters,
        sv: SpaceDynState,
        dt: float,
        gravity: np.ndarray = np.array([0.0, 0.0, 0.0])
    ) -> SpaceDynState:
        """Forward dynamics with Runge-Kutta integration.

        Convenience function combining f_dyn and int_sr.

        Args:
            lp: ModelParameters containing model information
            sv: SpaceDynState containing current state
            dt: Time step [s]
            gravity: Gravity vector [m/s^2]

        Returns:
            SpaceDynState: Updated state after one time step
        """
        return Dynamics.int_sr(lp, sv, dt, gravity)
