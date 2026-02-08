"""
Unit tests for kinematics functions.
"""

import pytest
import numpy as np
from spacedyn import ModelParameters, SpaceDynState, Kinematics, CoordinateTransforms
from spacedyn.models import create_simple_2link_model, create_free_flying_robot


class TestCalcPos:
    """Test position calculation."""

    def test_zero_configuration(self):
        """Test position calculation at zero configuration."""
        lp = create_simple_2link_model()
        sv = SpaceDynState()
        sv.initialize(lp.num_links, lp.num_joints)

        # Set zero angles
        sv.joint_angles = np.array([0.0, 0.0])

        # Compute positions
        sv = CoordinateTransforms.calc_aa(lp, sv)
        sv = Kinematics.calc_pos(lp, sv)

        # Check that positions are computed
        assert len(sv.link_positions) == lp.num_links

    def test_nonzero_configuration(self):
        """Test position calculation at nonzero configuration."""
        lp = create_simple_2link_model()
        sv = SpaceDynState()
        sv.initialize(lp.num_links, lp.num_joints)

        # Set nonzero angles
        sv.joint_angles = np.array([np.pi/4, -np.pi/4])

        # Compute positions
        sv = CoordinateTransforms.calc_aa(lp, sv)
        sv = Kinematics.calc_pos(lp, sv)

        # Check that positions are computed
        assert len(sv.link_positions) == lp.num_links
        for pos in sv.link_positions:
            assert pos.shape == (3,)


class TestCalcVel:
    """Test velocity calculation."""

    def test_zero_velocity(self):
        """Test velocity calculation with zero joint velocities."""
        lp = create_simple_2link_model()
        sv = SpaceDynState()
        sv.initialize(lp.num_links, lp.num_joints)

        sv.joint_angles = np.array([0.5, 0.3])
        sv.joint_velocities = np.array([0.0, 0.0])

        # Compute kinematics
        sv = CoordinateTransforms.calc_aa(lp, sv)
        sv = Kinematics.calc_pos(lp, sv)
        sv = Kinematics.calc_vel(lp, sv)

        # Check that velocities are computed
        assert len(sv.link_velocities) == lp.num_links
        assert len(sv.link_angular_velocities) == lp.num_links

    def test_nonzero_velocity(self):
        """Test velocity calculation with nonzero joint velocities."""
        lp = create_simple_2link_model()
        sv = SpaceDynState()
        sv.initialize(lp.num_links, lp.num_joints)

        sv.joint_angles = np.array([0.5, 0.3])
        sv.joint_velocities = np.array([0.1, -0.2])

        # Compute kinematics
        sv = CoordinateTransforms.calc_aa(lp, sv)
        sv = Kinematics.calc_pos(lp, sv)
        sv = Kinematics.calc_vel(lp, sv)

        # Check that velocities are computed
        assert len(sv.link_velocities) == lp.num_links
        assert len(sv.link_angular_velocities) == lp.num_links


class TestForwardKinematics:
    """Test forward kinematics."""

    def test_f_kin_e_basic(self):
        """Test basic forward kinematics."""
        lp = create_simple_2link_model()
        sv = SpaceDynState()
        sv.initialize(lp.num_links, lp.num_joints)

        sv.joint_angles = np.array([0.0, 0.0])

        # Compute kinematics
        sv = CoordinateTransforms.calc_aa(lp, sv)
        sv = Kinematics.calc_pos(lp, sv)

        # Get end effector pose
        pos, ori = Kinematics.f_kin_e(lp, sv, lp.num_links - 1)

        # Check shapes
        assert pos.shape == (3,)
        assert ori.shape == (3, 3)

    def test_f_kin_e_nonzero(self):
        """Test forward kinematics with nonzero angles."""
        lp = create_simple_2link_model()
        sv = SpaceDynState()
        sv.initialize(lp.num_links, lp.num_joints)

        sv.joint_angles = np.array([np.pi/4, np.pi/4])

        # Compute kinematics
        sv = CoordinateTransforms.calc_aa(lp, sv)
        sv = Kinematics.calc_pos(lp, sv)

        # Get end effector pose
        pos, ori = Kinematics.f_kin_e(lp, sv, lp.num_links - 1)

        # Check shapes
        assert pos.shape == (3,)
        assert ori.shape == (3, 3)
        assert np.allclose(np.linalg.det(ori), 1.0, atol=1e-5)  # Valid rotation matrix


class TestJacobian:
    """Test Jacobian calculation."""

    def test_calc_je_basic(self):
        """Test basic Jacobian calculation."""
        lp = create_simple_2link_model()
        sv = SpaceDynState()
        sv.initialize(lp.num_links, lp.num_joints)

        sv.joint_angles = np.array([0.5, 0.3])

        # Compute kinematics
        sv = CoordinateTransforms.calc_aa(lp, sv)
        sv = Kinematics.calc_pos(lp, sv)
        sv = Kinematics.calc_vel(lp, sv)

        # Compute Jacobian
        J_v, J_w = Kinematics.calc_je(lp, sv, lp.num_links - 1)

        # Check shapes
        assert J_v.shape == (3, lp.num_joints)
        assert J_w.shape == (3, lp.num_joints)

    def test_jacobian_dimensions(self):
        """Test that Jacobian has correct dimensions for different robots."""
        lp_free = create_free_flying_robot()
        sv_free = SpaceDynState()
        sv_free.initialize(lp_free.num_links, lp_free.num_joints)

        sv_free.joint_angles = np.array([0.5, 0.3, 0.2])

        # Compute kinematics
        sv_free = CoordinateTransforms.calc_aa(lp_free, sv_free)
        sv_free = Kinematics.calc_pos(lp_free, sv_free)
        sv_free = Kinematics.calc_vel(lp_free, sv_free)

        # Compute Jacobian
        J_v, J_w = Kinematics.calc_je(lp_free, sv_free, lp_free.num_links - 1)

        # Check shapes
        assert J_v.shape == (3, lp_free.num_joints)
        assert J_w.shape == (3, lp_free.num_joints)


class TestInverseKinematics:
    """Test inverse kinematics."""

    def test_i_kine_basic(self):
        """Test basic inverse kinematics."""
        lp = create_simple_2link_model()
        sv = SpaceDynState()
        sv.initialize(lp.num_links, lp.num_joints)

        # Set initial configuration
        sv.joint_angles = np.array([0.5, 0.5])

        # Compute forward kinematics to get target
        sv = CoordinateTransforms.calc_aa(lp, sv)
        sv = Kinematics.calc_pos(lp, sv)
        target_pos, target_ori = Kinematics.f_kin_e(lp, sv, lp.num_links - 1)

        # Solve inverse kinematics
        sv.joint_angles = np.array([0.0, 0.0])  # Reset to different initial
        q_solution = Kinematics.i_kine(
            lp, sv, target_pos, target_ori,
            ee_index=lp.num_links - 1,
            max_iter=100,
            tol=1e-4,
            damping=0.01
        )

        # Check solution
        assert q_solution.shape == (lp.num_joints,)

    def test_i_kine_convergence(self):
        """Test that inverse kinematics converges to a solution."""
        lp = create_simple_2link_model()
        sv = SpaceDynState()
        sv.initialize(lp.num_links, lp.num_joints)

        # First, find a reachable position via forward kinematics
        sv.joint_angles = np.array([0.5, 0.3])
        sv = CoordinateTransforms.calc_aa(lp, sv)
        sv = Kinematics.calc_pos(lp, sv)
        target_pos, target_ori = Kinematics.f_kin_e(lp, sv, lp.num_links - 1)

        # Now try to recover it with inverse kinematics
        sv.joint_angles = np.array([0.0, 0.0])  # Different initial guess

        # Solve inverse kinematics
        q_solution = Kinematics.i_kine(
            lp, sv, target_pos, target_ori,
            ee_index=lp.num_links - 1,
            max_iter=200,
            tol=1e-4,
            damping=0.01
        )

        # Verify solution by forward kinematics
        sv.joint_angles = q_solution
        sv = CoordinateTransforms.calc_aa(lp, sv)
        sv = Kinematics.calc_pos(lp, sv)
        pos_verify, _ = Kinematics.f_kin_e(lp, sv, lp.num_links - 1)

        # Check that solution is close to target
        error = np.linalg.norm(target_pos - pos_verify)
        assert error < 0.1  # Reasonable tolerance for numerical IK


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
