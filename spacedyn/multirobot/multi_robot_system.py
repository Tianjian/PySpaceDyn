"""Multi-robot system for coordination."""

import numpy as np
from typing import List, Dict, Tuple, Optional, Callable
from dataclasses import dataclass
from spacedyn.models import ModelParameters, SpaceDynState


@dataclass
class RobotState:
    """State of a single robot.

    Attributes:
        id: Robot identifier
        position: Position vector [m]
        velocity: Velocity vector [m/s]
        orientation: Orientation (quaternion) [qw, qx, qy, qz]
        angular_velocity: Angular velocity [rad/s]
        state: Full SpaceDynState if available
    """
    id: int
    position: np.ndarray
    velocity: np.ndarray
    orientation: np.ndarray
    angular_velocity: np.ndarray
    state: Optional[SpaceDynState] = None


class MultiRobotSystem:
    """Multi-robot system for coordination and control."""

    def __init__(self, num_robots: int):
        """Initialize multi-robot system.

        Args:
            num_robots: Number of robots in the system
        """
        self.num_robots = num_robots
        self.robots: List[RobotState] = []
        self.models: List[ModelParameters] = []
        self.adjacency_matrix: np.ndarray = np.zeros((num_robots, num_robots))
        self.communication_range: float = 1000.0  # m
        self.sensing_range: float = 500.0  # m

        # Initialize robots
        for i in range(num_robots):
            self.robots.append(RobotState(
                id=i,
                position=np.zeros(3),
                velocity=np.zeros(3),
                orientation=np.array([1.0, 0.0, 0.0, 0.0]),
                angular_velocity=np.zeros(3)
            ))

    def add_robot_model(self, index: int, model: ModelParameters):
        """Add model for a robot.

        Args:
            index: Robot index
            model: ModelParameters for the robot
        """
        if index >= self.num_robots:
            raise ValueError("Robot index out of range")

        if len(self.models) <= index:
            self.models.extend([None] * (index + 1 - len(self.models)))

        self.models[index] = model

    def set_robot_state(
        self,
        index: int,
        position: np.ndarray,
        velocity: np.ndarray,
        orientation: np.ndarray = None
    ):
        """Set state of a robot.

        Args:
            index: Robot index
            position: Position vector [m]
            velocity: Velocity vector [m/s]
            orientation: Orientation quaternion
        """
        if index >= self.num_robots:
            raise ValueError("Robot index out of range")

        self.robots[index].position = np.asarray(position)
        self.robots[index].velocity = np.asarray(velocity)

        if orientation is not None:
            self.robots[index].orientation = np.asarray(orientation)

    def set_full_state(self, index: int, state: SpaceDynState):
        """Set full SpaceDynState for a robot.

        Args:
            index: Robot index
            state: SpaceDynState object
        """
        if index >= self.num_robots:
            raise ValueError("Robot index out of range")

        self.robots[index].state = state

    def get_robot_state(self, index: int) -> RobotState:
        """Get state of a robot.

        Args:
            index: Robot index

        Returns:
            RobotState object
        """
        if index >= self.num_robots:
            raise ValueError("Robot index out of range")

        return self.robots[index]

    def update_adjacency(self):
        """Update communication adjacency matrix based on positions."""
        for i in range(self.num_robots):
            for j in range(i + 1, self.num_robots):
                dist = np.linalg.norm(
                    self.robots[i].position - self.robots[j].position
                )

                # Bidirectional communication if within range
                connected = dist <= self.communication_range
                self.adjacency_matrix[i, j] = 1 if connected else 0
                self.adjacency_matrix[j, i] = 1 if connected else 0

    def get_neighbors(self, index: int) -> List[int]:
        """Get neighbor indices for a robot.

        Args:
            index: Robot index

        Returns:
            List of neighbor indices
        """
        if index >= self.num_robots:
            raise ValueError("Robot index out of range")

        neighbors = np.where(self.adjacency_matrix[index] > 0)[0]
        return neighbors.tolist()

    def get_relative_state(
        self,
        index1: int,
        index2: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Get relative position and velocity between two robots.

        Args:
            index1: First robot index
            index2: Second robot index

        Returns:
            Tuple of (relative_position, relative_velocity)
        """
        if index1 >= self.num_robots or index2 >= self.num_robots:
            raise ValueError("Robot index out of range")

        rel_pos = self.robots[index2].position - self.robots[index1].position
        rel_vel = self.robots[index2].velocity - self.robots[index1].velocity

        return rel_pos, rel_vel

    def get_center_of_mass(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get center of mass position and velocity of the system.

        Returns:
            Tuple of (position, velocity)
        """
        total_mass = 0.0
        weighted_pos = np.zeros(3)
        weighted_vel = np.zeros(3)

        for i, robot in enumerate(self.robots):
            if self.models and i < len(self.models) and self.models[i]:
                mass = self.models[i].base_params.mass
            else:
                mass = 1.0  # Default mass

            total_mass += mass
            weighted_pos += mass * robot.position
            weighted_vel += mass * robot.velocity

        if total_mass > 0:
            return weighted_pos / total_mass, weighted_vel / total_mass
        else:
            return np.zeros(3), np.zeros(3)

    def get_fleet_radius(self, center: np.ndarray = None) -> float:
        """Get maximum distance of robots from center.

        Args:
            center: Center position (uses COM if None)

        Returns:
            Fleet radius [m]
        """
        if center is None:
            center, _ = self.get_center_of_mass()

        max_dist = 0.0
        for robot in self.robots:
            dist = np.linalg.norm(robot.position - center)
            max_dist = max(max_dist, dist)

        return max_dist

    def propagate(
        self,
        dt: float,
        control_law: Callable[[int], np.ndarray] = None
    ):
        """Propagate all robots forward in time.

        Args:
            dt: Time step [s]
            control_law: Function returning control inputs for each robot
        """
        # Update adjacency
        self.update_adjacency()

        # Apply control and propagate
        for i, robot in enumerate(self.robots):
            if control_law is not None:
                control = control_law(i)
                # Apply control (simplified - would use actual dynamics)
                robot.velocity += control * dt

            # Propagate position
            robot.position += robot.velocity * dt

    def get_communication_graph(self) -> Dict[int, List[int]]:
        """Get communication graph as dictionary.

        Returns:
            Dictionary mapping robot IDs to neighbor lists
        """
        graph = {}
        for i in range(self.num_robots):
            graph[i] = self.get_neighbors(i)
        return graph

    def is_fully_connected(self) -> bool:
        """Check if all robots are connected.

        Returns:
            True if graph is fully connected
        """
        from collections import deque

        visited = set()
        queue = deque([0])

        while queue:
            node = queue.popleft()
            if node in visited:
                continue
            visited.add(node)
            queue.extend(self.get_neighbors(node))

        return len(visited) == self.num_robots

    def get_formation_error(
        self,
        desired_positions: List[np.ndarray]
    ) -> float:
        """Calculate formation error.

        Args:
            desired_positions: List of desired positions for each robot

        Returns:
            Root mean square error [m]
        """
        if len(desired_positions) != self.num_robots:
            raise ValueError("Number of desired positions must match number of robots")

        total_error = 0.0
        for i in range(self.num_robots):
            error = np.linalg.norm(
                self.robots[i].position - desired_positions[i]
            )
            total_error += error**2

        return np.sqrt(total_error / self.num_robots)
