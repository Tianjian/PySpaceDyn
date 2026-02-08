"""Coordinate transformation calculations."""

import numpy as np
from typing import Tuple
from spacedyn.models import ModelParameters, SpaceDynState


class CoordinateTransforms:
    """Coordinate transformation calculations for multi-body systems.

    This class provides static methods for computing coordinate transformations
    between different reference frames, including RPY and quaternion conversions.
    """

    @staticmethod
    def calc_aa(lp: ModelParameters, sv: SpaceDynState) -> SpaceDynState:
        """Compute coordinate transformation matrices AA.

        AA[:, i*3:i*3+3] is the transformation matrix from link i frame to inertial frame.

        Args:
            lp: ModelParameters containing model information
            sv: SpaceDynState containing current joint angles

        Returns:
            SpaceDynState: Updated state with transform_matrices computed
        """
        num_q = lp.num_q
        BB = lp.connectivity
        Qi = lp.Qi
        A0 = sv.base_orientation

        # Initialize or clear transform matrices
        if len(sv.transform_matrices) != num_q:
            sv.transform_matrices = [np.eye(3) for _ in range(num_q)]

        # Compute transformation matrix for each link
        for i in range(num_q):
            # Get orientation of this joint (RPY)
            q_i = Qi[:, i] + (sv.joint_angles[i] if i < len(sv.joint_angles) else 0)
            A_q = CoordinateTransforms.rpy2dc(q_i)

            if BB[i] == -1:
                # Connected to base
                sv.transform_matrices[i] = A0 @ A_q
            else:
                # Connected to another link
                sv.transform_matrices[i] = sv.transform_matrices[BB[i]] @ A_q

        return sv

    @staticmethod
    def rpy2dc(rpy: np.ndarray) -> np.ndarray:
        """Convert Roll-Pitch-Yaw angles to direction cosine matrix.

        Using Z-Y-X Euler angle convention (yaw-pitch-roll).
        R = Rz(yaw) @ Ry(pitch) @ Rx(roll)

        Args:
            rpy: 3-element vector [roll, pitch, yaw] in radians

        Returns:
            np.ndarray: 3x3 direction cosine matrix
        """
        roll, pitch, yaw = rpy

        # Rotation matrix about X-axis (roll)
        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(roll), -np.sin(roll)],
            [0, np.sin(roll), np.cos(roll)]
        ])

        # Rotation matrix about Y-axis (pitch)
        Ry = np.array([
            [np.cos(pitch), 0, np.sin(pitch)],
            [0, 1, 0],
            [-np.sin(pitch), 0, np.cos(pitch)]
        ])

        # Rotation matrix about Z-axis (yaw)
        Rz = np.array([
            [np.cos(yaw), -np.sin(yaw), 0],
            [np.sin(yaw), np.cos(yaw), 0],
            [0, 0, 1]
        ])

        # Combined rotation: R = Rz * Ry * Rx
        return Rz @ Ry @ Rx

    @staticmethod
    def dc2rpy(dc: np.ndarray) -> np.ndarray:
        """Convert direction cosine matrix to Roll-Pitch-Yaw angles.

        Args:
            dc: 3x3 direction cosine matrix

        Returns:
            np.ndarray: 3-element vector [roll, pitch, yaw] in radians
        """
        # Pitch (singularity at +/- 90 degrees)
        sy = np.sqrt(dc[0, 0]**2 + dc[1, 0]**2)
        singular = sy < 1e-6

        if not singular:
            roll = np.arctan2(dc[2, 1], dc[2, 2])
            pitch = np.arctan2(-dc[2, 0], sy)
            yaw = np.arctan2(dc[1, 0], dc[0, 0])
        else:
            # Gimbal lock case
            roll = np.arctan2(-dc[1, 2], dc[1, 1])
            pitch = np.arctan2(-dc[2, 0], sy)
            yaw = 0

        return np.array([roll, pitch, yaw])

    @staticmethod
    def qtn2dc(qtn: np.ndarray) -> np.ndarray:
        """Convert quaternion to direction cosine matrix.

        Quaternion format: [q0, q1, q2, q3] where q0 is the scalar part.

        Args:
            qtn: 4-element quaternion [q0, q1, q2, q3]

        Returns:
            np.ndarray: 3x3 direction cosine matrix
        """
        q0, q1, q2, q3 = qtn

        return np.array([
            [1 - 2*(q2**2 + q3**2), 2*(q1*q2 - q0*q3), 2*(q1*q3 + q0*q2)],
            [2*(q1*q2 + q0*q3), 1 - 2*(q1**2 + q3**2), 2*(q2*q3 - q0*q1)],
            [2*(q1*q3 - q0*q2), 2*(q2*q3 + q0*q1), 1 - 2*(q1**2 + q2**2)]
        ])

    @staticmethod
    def dc2qtn(dc: np.ndarray) -> np.ndarray:
        """Convert direction cosine matrix to quaternion.

        Args:
            dc: 3x3 direction cosine matrix

        Returns:
            np.ndarray: 4-element quaternion [q0, q1, q2, q3]
        """
        # Compute quaternion elements
        trace = np.trace(dc)

        if trace > 0:
            S = np.sqrt(trace + 1.0) * 2
            q0 = 0.25 * S
            q1 = (dc[2, 1] - dc[1, 2]) / S
            q2 = (dc[0, 2] - dc[2, 0]) / S
            q3 = (dc[1, 0] - dc[0, 1]) / S
        elif (dc[0, 0] > dc[1, 1]) and (dc[0, 0] > dc[2, 2]):
            S = np.sqrt(1.0 + dc[0, 0] - dc[1, 1] - dc[2, 2]) * 2
            q0 = (dc[2, 1] - dc[1, 2]) / S
            q1 = 0.25 * S
            q2 = (dc[0, 1] + dc[1, 0]) / S
            q3 = (dc[0, 2] + dc[2, 0]) / S
        elif dc[1, 1] > dc[2, 2]:
            S = np.sqrt(1.0 + dc[1, 1] - dc[0, 0] - dc[2, 2]) * 2
            q0 = (dc[0, 2] - dc[2, 0]) / S
            q1 = (dc[0, 1] + dc[1, 0]) / S
            q2 = 0.25 * S
            q3 = (dc[1, 2] + dc[2, 1]) / S
        else:
            S = np.sqrt(1.0 + dc[2, 2] - dc[0, 0] - dc[1, 1]) * 2
            q0 = (dc[1, 0] - dc[0, 1]) / S
            q1 = (dc[0, 2] + dc[2, 0]) / S
            q2 = (dc[1, 2] + dc[2, 1]) / S
            q3 = 0.25 * S

        # Normalize quaternion
        qtn = np.array([q0, q1, q2, q3])
        qtn = qtn / np.linalg.norm(qtn)

        return qtn

    @staticmethod
    def w2dQtn(qtn: np.ndarray, w: np.ndarray) -> np.ndarray:
        """Compute quaternion derivative from angular velocity.

        dq/dt = 0.5 * Q * w

        Args:
            qtn: 4-element quaternion [q0, q1, q2, q3]
            w: 3-element angular velocity vector [wx, wy, wz]

        Returns:
            np.ndarray: 4-element quaternion derivative [dq0/dt, dq1/dt, dq2/dt, dq3/dt]
        """
        q0, q1, q2, q3 = qtn
        wx, wy, wz = w

        dqdt = 0.5 * np.array([
            -q1*wx - q2*wy - q3*wz,
             q0*wx - q3*wy + q2*wz,
             q3*wx + q0*wy - q1*wz,
            -q2*wx + q1*wy + q0*wz
        ])

        return dqdt

    @staticmethod
    def normalize_quaternion(qtn: np.ndarray) -> np.ndarray:
        """Normalize quaternion to unit length.

        Args:
            qtn: 4-element quaternion

        Returns:
            np.ndarray: Normalized quaternion
        """
        norm = np.linalg.norm(qtn)
        if norm > 1e-10:
            return qtn / norm
        return np.array([1.0, 0.0, 0.0, 0.0])

    @staticmethod
    def quat_conjugate(qtn: np.ndarray) -> np.ndarray:
        """Compute quaternion conjugate.

        For a unit quaternion, the conjugate equals the inverse.

        Args:
            qtn: 4-element quaternion [q0, q1, q2, q3]

        Returns:
            np.ndarray: Conjugate quaternion [q0, -q1, -q2, -q3]
        """
        return np.array([qtn[0], -qtn[1], -qtn[2], -qtn[3]])

    @staticmethod
    def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        """Multiply two quaternions.

        Args:
            q1: First quaternion
            q2: Second quaternion

        Returns:
            np.ndarray: Product q1 * q2
        """
        a0, a1, a2, a3 = q1
        b0, b1, b2, b3 = q2

        return np.array([
            a0*b0 - a1*b1 - a2*b2 - a3*b3,
            a0*b1 + a1*b0 + a2*b3 - a3*b2,
            a0*b2 - a1*b3 + a2*b0 + a3*b1,
            a0*b3 + a1*b2 - a2*b1 + a3*b0
        ])
