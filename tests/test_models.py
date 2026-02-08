"""Tests for data models."""

import numpy as np
import pytest
from spacedyn.models import (
    LinkParameters,
    JointParameters,
    ModelParameters,
    SpaceDynState,
    create_simple_2link_model,
    create_free_flying_robot
)


class TestLinkParameters:
    """Test LinkParameters class."""

    def test_valid_parameters(self):
        """Test creating valid link parameters."""
        link = LinkParameters(
            mass=1.0,
            inertia=np.eye(3),
            center_of_mass=np.array([0.0, 0.0, 0.0]),
            length=1.0
        )
        assert link.mass == 1.0

    def test_negative_mass(self):
        """Test that negative mass raises error."""
        with pytest.raises(ValueError):
            LinkParameters(
                mass=-1.0,
                inertia=np.eye(3),
                center_of_mass=np.array([0.0, 0.0, 0.0]),
                length=1.0
            )

    def test_invalid_inertia_shape(self):
        """Test that invalid inertia shape raises error."""
        with pytest.raises(ValueError):
            LinkParameters(
                mass=1.0,
                inertia=np.eye(2),
                center_of_mass=np.array([0.0, 0.0, 0.0]),
                length=1.0
            )

    def test_serialization(self):
        """Test parameter serialization."""
        link = LinkParameters(
            mass=1.5,
            inertia=np.diag([0.1, 0.2, 0.3]),
            center_of_mass=np.array([0.1, 0.2, 0.3]),
            length=0.5,
            name="test_link"
        )

        data = link.to_dict()
        link2 = LinkParameters.from_dict(data)

        assert link.mass == link2.mass
        assert link.name == link2.name
        np.testing.assert_allclose(link.inertia, link2.inertia)


class TestJointParameters:
    """Test JointParameters class."""

    def test_revolute_joint(self):
        """Test creating revolute joint."""
        joint = JointParameters(
            joint_type='R',
            axis=np.array([0.0, 0.0, 1.0]),
            position=np.array([0.0, 0.0, 0.0])
        )
        assert joint.joint_type == 'R'

    def test_prismatic_joint(self):
        """Test creating prismatic joint."""
        joint = JointParameters(
            joint_type='P',
            axis=np.array([0.0, 0.0, 1.0]),
            position=np.array([0.0, 0.0, 0.0])
        )
        assert joint.joint_type == 'P'

    def test_invalid_joint_type(self):
        """Test that invalid joint type raises error."""
        with pytest.raises(ValueError):
            JointParameters(
                joint_type='X',
                axis=np.array([0.0, 0.0, 1.0]),
                position=np.array([0.0, 0.0, 0.0])
            )

    def test_axis_normalization(self):
        """Test that axis is normalized."""
        joint = JointParameters(
            joint_type='R',
            axis=np.array([1.0, 0.0, 0.0]),
            position=np.array([0.0, 0.0, 0.0])
        )
        norm = np.linalg.norm(joint.axis)
        np.testing.assert_allclose(norm, 1.0, rtol=1e-10)


class TestModelParameters:
    """Test ModelParameters class."""

    def test_simple_2link_model(self):
        """Test creating simple 2-link model."""
        model = create_simple_2link_model()
        assert model.num_links == 2
        assert len(model.link_params) == 2
        assert len(model.joint_params) == 2

    def test_free_flying_robot(self):
        """Test creating free-flying robot."""
        model = create_free_flying_robot()
        assert model.num_links == 2
        assert model.base_params.mass > 10.0  # Base should be massive

    def test_serialization(self):
        """Test model serialization."""
        model = create_simple_2link_model()
        data = model.to_dict()
        model2 = ModelParameters.from_dict(data)

        assert model.num_links == model2.num_links
        assert len(model.link_params) == len(model2.link_params)


class TestSpaceDynState:
    """Test SpaceDynState class."""

    def test_default_state(self):
        """Test creating default state."""
        state = SpaceDynState()
        np.testing.assert_allclose(state.base_position, np.zeros(3))
        np.testing.assert_allclose(state.base_orientation, np.eye(3))

    def test_initialize(self):
        """Test state initialization."""
        state = SpaceDynState()
        state.initialize(num_links=2, num_joints=2)

        assert len(state.joint_angles) == 2
        assert len(state.link_positions) == 2
        assert len(state.transform_matrices) == 2

    def test_copy(self):
        """Test state copying."""
        state1 = SpaceDynState()
        state1.base_position = np.array([1.0, 2.0, 3.0])

        state2 = state1.copy()
        state2.base_position[0] = 5.0

        assert state1.base_position[0] == 1.0
        assert state2.base_position[0] == 5.0

    def test_to_numpy_from_numpy(self):
        """Test numpy array conversion."""
        state1 = SpaceDynState()
        state1.initialize(num_links=2, num_joints=2)
        state1.joint_angles = np.array([0.5, -0.3])

        arr = state1.to_numpy()

        state2 = SpaceDynState()
        state2.from_numpy(arr, num_joints=2)

        np.testing.assert_allclose(state1.joint_angles, state2.joint_angles)
