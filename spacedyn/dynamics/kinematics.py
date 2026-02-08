"""Kinematics calculations."""

import numpy as np
from typing import List, Tuple
from spacedyn.models import ModelParameters, SpaceDynState
from .transformations import CoordinateTransforms
from .utils import cross, tilde


class Kinematics:
    """Kinematics calculations for multi-body systems.

    This class provides static methods for computing positions, velocities,
    Jacobians, and forward/inverse kinematics.
    """

    @staticmethod
    def calc_pos(lp: ModelParameters, sv: SpaceDynState) -> SpaceDynState:
        """Compute positions of all links (RR).

        Args:
            lp: ModelParameters containing model information
            sv: SpaceDynState containing joint angles and transformations

        Returns:
            SpaceDynState: Updated state with link_positions computed
        """
        num_q = lp.num_q
        BB = lp.connectivity
        cc = lp.cc
        c0 = lp.c0
        J_type = lp.J_type
        R0 = sv.base_position
        A0 = sv.base_orientation
        q = sv.joint_angles

        # Initialize link positions
        if len(sv.link_positions) != num_q:
            sv.link_positions = [np.zeros(3) for _ in range(num_q)]

        # Unit vector along z-axis
        Ez = np.array([0, 0, 1])

        # Compute position for each link
        for i in range(num_q):
            A_I_i = sv.transform_matrices[i]

            if BB[i] == -1:
                # Connected to base
                if J_type[i] == 'R':  # Revolute joint
                    sv.link_positions[i] = (
                        R0 + A0 @ c0[:, i] - A_I_i @ cc[:, i + 1, i + 1]
                    )
                else:  # Prismatic joint
                    sv.link_positions[i] = (
                        R0 + A0 @ c0[:, i] + A_I_i @ (Ez * q[i] - cc[:, i + 1, i + 1])
                    )
            else:
                # Connected to another link
                A_I_BB = sv.transform_matrices[BB[i]]
                RR_BB = sv.link_positions[BB[i]]

                if J_type[i] == 'R':  # Revolute joint
                    sv.link_positions[i] = (
                        RR_BB + A_I_BB @ cc[:, BB[i] + 1, i + 1] -
                        A_I_i @ cc[:, i + 1, i + 1]
                    )
                else:  # Prismatic joint
                    sv.link_positions[i] = (
                        RR_BB + A_I_BB @ cc[:, BB[i] + 1, i + 1] +
                        A_I_i @ (Ez * q[i] - cc[:, i + 1, i + 1])
                    )

        return sv

    @staticmethod
    def calc_vel(lp: ModelParameters, sv: SpaceDynState) -> SpaceDynState:
        """Compute velocities of all links (vv and ww).

        Args:
            lp: ModelParameters containing model information
            sv: SpaceDynState containing positions and joint velocities

        Returns:
            SpaceDynState: Updated state with link_velocities and
                          link_angular_velocities computed
        """
        num_q = lp.num_q
        BB = lp.connectivity
        cc = lp.cc
        c0 = lp.c0
        J_type = lp.J_type
        v0 = sv.base_velocity
        w0 = sv.base_angular_velocity
        A0 = sv.base_orientation
        q = sv.joint_angles
        qd = sv.joint_velocities

        # Initialize link velocities
        if len(sv.link_velocities) != num_q:
            sv.link_velocities = [np.zeros(3) for _ in range(num_q)]
        if len(sv.link_angular_velocities) != num_q:
            sv.link_angular_velocities = [np.zeros(3) for _ in range(num_q)]

        # Unit vector along z-axis
        Ez = np.array([0, 0, 1])

        # Compute velocity for each link
        for i in range(num_q):
            A_I_i = sv.transform_matrices[i]

            if BB[i] == -1:
                # Connected to base
                if J_type[i] == 'R':  # Revolute joint
                    sv.link_angular_velocities[i] = w0 + A_I_i @ Ez * qd[i]
                    sv.link_velocities[i] = (
                        v0 + cross(w0, A0 @ c0[:, i]) -
                        cross(sv.link_angular_velocities[i], A_I_i @ cc[:, i + 1, i + 1])
                    )
                else:  # Prismatic joint
                    sv.link_angular_velocities[i] = w0
                    sv.link_velocities[i] = (
                        v0 + cross(w0, A0 @ c0[:, i]) -
                        cross(w0, A_I_i @ cc[:, i + 1, i + 1]) +
                        cross(w0, A_I_i @ Ez * q[i]) + A_I_i @ Ez * qd[i]
                    )
            else:
                # Connected to another link
                A_I_BB = sv.transform_matrices[BB[i]]
                v_BB = sv.link_velocities[BB[i]]
                w_BB = sv.link_angular_velocities[BB[i]]

                if J_type[i] == 'R':  # Revolute joint
                    sv.link_angular_velocities[i] = w_BB + A_I_i @ Ez * qd[i]
                    sv.link_velocities[i] = (
                        v_BB + cross(w_BB, A_I_BB @ cc[:, BB[i] + 1, i + 1]) -
                        cross(sv.link_angular_velocities[i], A_I_i @ cc[:, i + 1, i + 1])
                    )
                else:  # Prismatic joint
                    sv.link_angular_velocities[i] = w_BB
                    sv.link_velocities[i] = (
                        v_BB + cross(w_BB, A_I_BB @ cc[:, BB[i] + 1, i + 1]) -
                        cross(w_BB, A_I_i @ cc[:, i + 1, i + 1]) +
                        cross(w_BB, A_I_i @ Ez * q[i]) + A_I_i @ Ez * qd[i]
                    )

        return sv

    @staticmethod
    def f_kin_e(
        lp: ModelParameters,
        sv: SpaceDynState,
        ee_index: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Forward kinematics - compute end effector position and orientation.

        Args:
            lp: ModelParameters containing model information
            sv: SpaceDynState containing current state
            ee_index: Index of the end effector link

        Returns:
            Tuple[np.ndarray, np.ndarray]: (position, orientation)
                position: 3-element position vector in inertial frame
                orientation: 3x3 orientation matrix in inertial frame
        """
        # Ensure transformations are computed
        if len(sv.transform_matrices) == 0:
            sv = CoordinateTransforms.calc_aa(lp, sv)

        # Ensure positions are computed
        if len(sv.link_positions) == 0:
            sv = Kinematics.calc_pos(lp, sv)

        # End effector position
        position = sv.link_positions[ee_index]

        # End effector orientation
        orientation = sv.transform_matrices[ee_index]

        return position, orientation

    @staticmethod
    def calc_je(
        lp: ModelParameters,
        sv: SpaceDynState,
        ee_index: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute Jacobian matrix for end effector.

        J = [J_v; J_w]
        where J_v is the translational Jacobian and J_w is the rotational Jacobian.

        Args:
            lp: ModelParameters containing model information
            sv: SpaceDynState containing current state
            ee_index: Index of the end effector link

        Returns:
            Tuple[np.ndarray, np.ndarray]: (J_v, J_w)
                J_v: 3 x num_q translational Jacobian
                J_w: 3 x num_q rotational Jacobian
        """
        num_q = lp.num_q
        BB = lp.connectivity
        cc = lp.cc
        J_type = lp.J_type
        Ez = np.array([0, 0, 1])

        # Ensure positions are computed
        if len(sv.link_positions) == 0:
            sv = Kinematics.calc_pos(lp, sv)

        # End effector position
        Re = sv.link_positions[ee_index]
        R0 = sv.base_position

        # Initialize Jacobians
        J_v = np.zeros((3, num_q))
        J_w = np.zeros((3, num_q))

        # Compute relative position vector from base to end effector
        Re0 = Re - R0
        if ee_index < len(sv.transform_matrices):
            A_e = sv.transform_matrices[ee_index]
            ce = lp.link_params[ee_index].center_of_mass
            Re0 = Re - R0 + A_e @ ce

        # Compute Jacobian for each joint
        for j in range(num_q):
            if BB[j] == -1:
                # Connected to base
                if J_type[j] == 'R':
                    z_j = sv.transform_matrices[j] @ Ez
                    J_v[:, j] = cross(z_j, Re0)
                    J_w[:, j] = z_j
                else:  # Prismatic
                    z_j = sv.transform_matrices[j] @ Ez
                    J_v[:, j] = z_j
                    J_w[:, j] = np.zeros(3)
            else:
                # Connected to another link
                # Simplified version - full implementation would trace the chain
                if J_type[j] == 'R':
                    z_j = sv.transform_matrices[j] @ Ez
                    if j < len(sv.link_positions):
                        Rj = sv.link_positions[j]
                        Rej = Re - Rj
                        J_v[:, j] = cross(z_j, Rej)
                    J_w[:, j] = z_j
                else:  # Prismatic
                    z_j = sv.transform_matrices[j] @ Ez
                    J_v[:, j] = z_j
                    J_w[:, j] = np.zeros(3)

        return J_v, J_w

    @staticmethod
    def i_kine(
        lp: ModelParameters,
        sv: SpaceDynState,
        target_pos: np.ndarray,
        target_ori: np.ndarray,
        ee_index: int = -1,
        max_iter: int = 100,
        tol: float = 1e-6,
        damping: float = 0.01
    ) -> np.ndarray:
        """Inverse kinematics using damped least squares.

        Solves for joint angles to achieve desired end effector pose.

        Args:
            lp: ModelParameters containing model information
            sv: SpaceDynState containing current state
            target_pos: Desired end effector position [3]
            target_ori: Desired end effector orientation (3x3 matrix)
            ee_index: Index of end effector (default: last link)
            max_iter: Maximum number of iterations
            tol: Convergence tolerance
            damping: Damping factor for damped least squares

        Returns:
            np.ndarray: Joint angles that achieve (approximately) the target pose
        """
        if ee_index == -1:
            ee_index = lp.num_links - 1

        # Use initial joint angles
        q = sv.joint_angles.copy()

        for _ in range(max_iter):
            # Update state with current q
            sv.joint_angles = q
            sv = CoordinateTransforms.calc_aa(lp, sv)
            sv = Kinematics.calc_pos(lp, sv)

            # Compute current end effector pose
            pos, ori = Kinematics.f_kin_e(lp, sv, ee_index)

            # Compute error
            pos_error = target_pos - pos
            ori_error = 0.5 * (cross(ori[:, 0], target_ori[:, 0]) +
                              cross(ori[:, 1], target_ori[:, 1]) +
                              cross(ori[:, 2], target_ori[:, 2]))

            error = np.concatenate([pos_error, ori_error])

            # Check convergence
            if np.linalg.norm(error) < tol:
                break

            # Compute Jacobian
            J_v, J_w = Kinematics.calc_je(lp, sv, ee_index)
            J = np.vstack([J_v, J_w])

            # Damped least squares solution
            J_pinv = J.T @ np.linalg.inv(J @ J.T + damping**2 * np.eye(6))
            dq = J_pinv @ error

            # Update joint angles
            q += dq

            # Apply joint limits
            for i, (j_min, j_max) in enumerate(
                [jp.limits for jp in lp.joint_params]
            ):
                q[i] = np.clip(q[i], j_min, j_max)

        return q
