"""Tests for multi-robot system module."""

import numpy as np
import pytest
from spacedyn.multirobot import (
    MultiRobotSystem,
    FormationControl,
    CollisionAvoidance,
    TaskAllocation,
    Task,
    RobotCapabilities,
)


class TestMultiRobotSystem:
    """Tests for MultiRobotSystem class."""

    def test_initialization(self):
        """Test system initialization."""
        system = MultiRobotSystem(num_robots=3)
        assert system.num_robots == 3
        assert len(system.robots) == 3

    def test_set_robot_state(self):
        """Test setting robot state."""
        system = MultiRobotSystem(num_robots=2)
        position = np.array([1.0, 0, 0])
        velocity = np.array([0.5, 0, 0])

        system.set_robot_state(0, position, velocity)

        assert np.allclose(system.robots[0].position, position)
        assert np.allclose(system.robots[0].velocity, velocity)

    def test_update_adjacency(self):
        """Test adjacency matrix update."""
        system = MultiRobotSystem(num_robots=3)
        system.set_robot_state(0, np.array([0, 0, 0]), np.zeros(3))
        system.set_robot_state(1, np.array([100, 0, 0]), np.zeros(3))
        system.set_robot_state(2, np.array([2000, 0, 0]), np.zeros(3))

        system.update_adjacency()

        # Robots 0 and 1 should be connected (100m < 1000m)
        assert system.adjacency_matrix[0, 1] == 1
        # Robots 0 and 2 should not be connected (2000m > 1000m)
        assert system.adjacency_matrix[0, 2] == 0

    def test_get_neighbors(self):
        """Test getting neighbors."""
        system = MultiRobotSystem(num_robots=3)
        system.set_robot_state(0, np.array([0, 0, 0]), np.zeros(3))
        system.set_robot_state(1, np.array([100, 0, 0]), np.zeros(3))
        system.update_adjacency()

        neighbors = system.get_neighbors(0)
        assert 1 in neighbors

    def test_get_center_of_mass(self):
        """Test center of mass calculation."""
        system = MultiRobotSystem(num_robots=3)
        system.set_robot_state(0, np.array([1, 0, 0]), np.zeros(3))
        system.set_robot_state(1, np.array([-1, 0, 0]), np.zeros(3))
        system.set_robot_state(2, np.array([0, 1, 0]), np.zeros(3))

        com, _ = system.get_center_of_mass()
        expected = np.array([0, 1/3, 0])
        assert np.allclose(com, expected)

    def test_is_fully_connected(self):
        """Test connectivity check."""
        system = MultiRobotSystem(num_robots=3)
        system.set_robot_state(0, np.array([0, 0, 0]), np.zeros(3))
        system.set_robot_state(1, np.array([100, 0, 0]), np.zeros(3))
        system.set_robot_state(2, np.array([200, 0, 0]), np.zeros(3))
        system.update_adjacency()

        assert system.is_fully_connected() is True


class TestFormationControl:
    """Tests for FormationControl class."""

    def test_circular_formation(self):
        """Test circular formation generation."""
        system = MultiRobotSystem(num_robots=4)
        positions = FormationControl.circular_formation(
            system, radius=100, center=np.zeros(3)
        )
        assert len(positions) == 4
        # Check radius
        for pos in positions:
            assert np.isclose(np.linalg.norm(pos), 100, atol=1)

    def test_linear_formation(self):
        """Test linear formation generation."""
        system = MultiRobotSystem(num_robots=3)
        positions = FormationControl.linear_formation(
            system, spacing=50, direction=np.array([1, 0, 0])
        )
        assert len(positions) == 3
        # Check spacing
        dist01 = np.linalg.norm(positions[1] - positions[0])
        dist12 = np.linalg.norm(positions[2] - positions[1])
        assert np.isclose(dist01, 50)
        assert np.isclose(dist12, 50)

    def test_consensus_control(self):
        """Test consensus control law."""
        system = MultiRobotSystem(num_robots=3)
        system.set_robot_state(0, np.array([0, 0, 0]), np.zeros(3))
        system.set_robot_state(1, np.array([100, 0, 0]), np.zeros(3))
        system.update_adjacency()

        controls = FormationControl.consensus_control(system, gain=1.0)
        assert controls.shape == (3, 3)
        # Robot 0 should move toward robot 1
        assert controls[0, 0] > 0


class TestCollisionAvoidance:
    """Tests for CollisionAvoidance class."""

    def test_check_collision(self):
        """Test collision detection."""
        pos1 = np.array([0, 0, 0])
        pos2 = np.array([1.0, 0, 0])
        radius = 1.0

        # No collision
        assert CollisionAvoidance.check_collision(pos1, pos2, radius, radius) is False

        # Collision
        pos2_close = np.array([1.4, 0, 0])
        assert CollisionAvoidance.check_collision(pos1, pos2_close, radius, radius) is True

    def test_separation_force(self):
        """Test separation force calculation."""
        pos1 = np.array([0, 0, 0])
        pos2 = np.array([1.5, 0, 0])
        force = CollisionAvoidance.separation_force(pos1, pos2, separation_distance=5.0, gain=1.0)

        assert len(force) == 3
        # Force should repel from robot 2
        assert force[0] < 0

    def test_potential_field_avoidance(self):
        """Test potential field avoidance."""
        system = MultiRobotSystem(num_robots=3)
        system.set_robot_state(0, np.array([0, 0, 0]), np.zeros(3))
        system.set_robot_state(1, np.array([5, 0, 0]), np.zeros(3))
        system.update_adjacency()

        forces = CollisionAvoidance.potential_field_avoidance(
            system, robot_radius=1.0, repulsive_gain=1.0
        )
        assert forces.shape == (3, 3)


class TestTaskAllocation:
    """Tests for TaskAllocation class."""

    def test_greedy_assignment(self):
        """Test greedy task assignment."""
        robots = [
            RobotCapabilities(id=0, position=np.array([0, 0, 0]), skills=['move']),
            RobotCapabilities(id=1, position=np.array([10, 0, 0]), skills=['move']),
        ]

        tasks = [
            Task(id=0, position=np.array([5, 0, 0]), deadline=100, priority=1.0, required_robots=1),
            Task(id=1, position=np.array([15, 0, 0]), deadline=100, priority=1.0, required_robots=1),
        ]

        assignment = TaskAllocation.greedy_assignment(robots, tasks)
        assert 0 in assignment or 1 in assignment

    def test_auction_algorithm(self):
        """Test auction algorithm."""
        robots = [
            RobotCapabilities(id=0, position=np.array([0, 0, 0]), skills=['move']),
            RobotCapabilities(id=1, position=np.array([10, 0, 0]), skills=['move']),
        ]

        tasks = [
            Task(id=0, position=np.array([5, 0, 0]), deadline=100, priority=1.0, required_robots=1),
            Task(id=1, position=np.array([15, 0, 0]), deadline=100, priority=1.0, required_robots=1),
        ]

        assignment = TaskAllocation.auction_algorithm(robots, tasks)
        assert len(assignment) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
