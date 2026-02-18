"""Formation control algorithms."""

import numpy as np
from typing import List, Tuple, Optional
from .multi_robot_system import MultiRobotSystem


class FormationControl:
    """Formation control for multi-robot systems."""

    @staticmethod
    def consensus_control(
        system: MultiRobotSystem,
        gain: float = 1.0
    ) -> np.ndarray:
        """Consensus control law for position consensus.

        Args:
            system: Multi-robot system
            gain: Control gain

        Returns:
            Array of control inputs for each robot
        """
        controls = []
        n = system.num_robots

        for i in range(n):
            # Consensus: u_i = sum(gain * (x_j - x_i))
            control = np.zeros(3)
            neighbors = system.get_neighbors(i)

            for j in neighbors:
                rel_pos, _ = system.get_relative_state(i, j)
                control += gain * rel_pos

            controls.append(control)

        return np.array(controls)

    @staticmethod
    def leader_follower(
        system: MultiRobotSystem,
        leader_index: int,
        desired_offset: np.ndarray,
        position_gain: float = 1.0,
        velocity_gain: float = 0.5
    ) -> np.ndarray:
        """Leader-follower formation control.

        Args:
            system: Multi-robot system
            leader_index: Index of leader robot
            desired_offset: Desired offset from leader [m]
            position_gain: Position control gain
            velocity_gain: Velocity control gain

        Returns:
            Array of control inputs for each robot
        """
        controls = []
        n = system.num_robots

        leader_pos = system.robots[leader_index].position
        leader_vel = system.robots[leader_index].velocity

        for i in range(n):
            if i == leader_index:
                # Leader can have its own control
                controls.append(np.zeros(3))
                continue

            # Follower control
            robot_pos = system.robots[i].position
            robot_vel = system.robots[i].velocity

            # Desired position
            desired_pos = leader_pos + desired_offset

            # Position error
            pos_error = desired_pos - robot_pos
            vel_error = leader_vel - robot_vel

            # PD control
            control = position_gain * pos_error + velocity_gain * vel_error
            controls.append(control)

        return np.array(controls)

    @staticmethod
    def virtual_structure(
        system: MultiRobotSystem,
        desired_formation: List[np.ndarray],
        position_gain: float = 1.0,
        velocity_gain: float = 0.5
    ) -> np.ndarray:
        """Virtual structure formation control.

        Treats formation as rigid structure and controls each robot.

        Args:
            system: Multi-robot system
            desired_formation: List of desired positions in formation frame
            position_gain: Position control gain
            velocity_gain: Velocity control gain

        Returns:
            Array of control inputs for each robot
        """
        controls = []
        n = system.num_robots

        if len(desired_formation) != n:
            raise ValueError("Formation size must match number of robots")

        # Get current center of mass
        center_pos, center_vel = system.get_center_of_mass()

        for i in range(n):
            # Desired position in inertial frame
            desired_pos = center_pos + desired_formation[i]

            robot_pos = system.robots[i].position
            robot_vel = system.robots[i].velocity

            # Error terms
            pos_error = desired_pos - robot_pos
            vel_error = center_vel - robot_vel

            # PD control
            control = position_gain * pos_error + velocity_gain * vel_error
            controls.append(control)

        return np.array(controls)

    @staticmethod
    def circular_formation(
        system: MultiRobotSystem,
        radius: float,
        center: np.ndarray = None,
        angular_velocity: float = 0.0
    ) -> List[np.ndarray]:
        """Generate desired positions for circular formation.

        Args:
            system: Multi-robot system
            radius: Formation radius [m]
            center: Center of formation [m]
            angular_velocity: Angular velocity of rotation [rad/s]

        Returns:
            List of desired positions for each robot
        """
        n = system.num_robots

        if center is None:
            center, _ = system.get_center_of_mass()

        positions = []
        for i in range(n):
            angle = 2 * np.pi * i / n

            # Position on circle
            pos = center + radius * np.array([
                np.cos(angle),
                np.sin(angle),
                0.0
            ])

            positions.append(pos)

        return positions

    @staticmethod
    def triangular_formation(
        system: MultiRobotSystem,
        side_length: float,
        center: np.ndarray = None
    ) -> List[np.ndarray]:
        """Generate desired positions for triangular formation.

        Args:
            system: Multi-robot system
            side_length: Length of each side [m]
            center: Center of triangle [m]

        Returns:
            List of desired positions for each robot
        """
        n = system.num_robots

        if center is None:
            center, _ = system.get_center_of_mass()

        positions = []
        if n == 3:
            # Equilateral triangle
            h = side_length * np.sqrt(3) / 2
            positions = [
                center + np.array([0, 2*h/3, 0]),
                center + np.array([-side_length/2, -h/3, 0]),
                center + np.array([side_length/2, -h/3, 0])
            ]
        else:
            # For n != 3, approximate with polygon
            for i in range(n):
                angle = 2 * np.pi * i / n - np.pi/2
                pos = center + (side_length/2) * np.array([
                    np.cos(angle),
                    np.sin(angle),
                    0.0
                ])
                positions.append(pos)

        return positions

    @staticmethod
    def linear_formation(
        system: MultiRobotSystem,
        spacing: float,
        direction: np.ndarray = None,
        center: np.ndarray = None
    ) -> List[np.ndarray]:
        """Generate desired positions for linear formation.

        Args:
            system: Multi-robot system
            spacing: Spacing between robots [m]
            direction: Direction vector (default: x-axis)
            center: Center of formation [m]

        Returns:
            List of desired positions for each robot
        """
        n = system.num_robots

        if direction is None:
            direction = np.array([1.0, 0.0, 0.0])
        else:
            direction = direction / np.linalg.norm(direction)

        if center is None:
            center, _ = system.get_center_of_mass()

        positions = []
        # Place robots centered around formation center
        offset = (n - 1) * spacing / 2

        for i in range(n):
            pos = center + direction * (i * spacing - offset)
            positions.append(pos)

        return positions

    @staticmethod
    def potential_field_control(
        system: MultiRobotSystem,
        desired_positions: List[np.ndarray],
        attractive_gain: float = 1.0,
        repulsive_gain: float = 0.5,
        repulsive_radius: float = 10.0
    ) -> np.ndarray:
        """Potential field-based formation control.

        Uses attractive force to goal and repulsive force from neighbors.

        Args:
            system: Multi-robot system
            desired_positions: List of desired positions
            attractive_gain: Attractive force gain
            repulsive_gain: Repulsive force gain
            repulsive_radius: Radius for repulsive force [m]

        Returns:
            Array of control inputs for each robot
        """
        controls = []
        n = system.num_robots

        for i in range(n):
            # Attractive force to desired position
            robot_pos = system.robots[i].position
            desired_pos = desired_positions[i]

            f_attractive = attractive_gain * (desired_pos - robot_pos)

            # Repulsive force from neighbors
            f_repulsive = np.zeros(3)
            neighbors = system.get_neighbors(i)

            for j in neighbors:
                neighbor_pos = system.robots[j].position
                dist = np.linalg.norm(neighbor_pos - robot_pos)

                if dist < repulsive_radius and dist > 0:
                    # Repulsive force: proportional to 1/distance
                    direction = (robot_pos - neighbor_pos) / dist
                    f_repulsive += repulsive_gain * (1/dist - 1/repulsive_radius) * direction / dist**2

            control = f_attractive + f_repulsive
            controls.append(control)

        return np.array(controls)

    @staticmethod
    def get_formation_error(
        system: MultiRobotSystem,
        desired_positions: List[np.ndarray]
    ) -> float:
        """Calculate formation error.

        Args:
            system: Multi-robot system
            desired_positions: List of desired positions

        Returns:
            Root mean square error [m]
        """
        return system.get_formation_error(desired_positions)

    @staticmethod
    def scale_formation(
        positions: List[np.ndarray],
        scale_factor: float,
        center: np.ndarray = None
    ) -> List[np.ndarray]:
        """Scale formation about center.

        Args:
            positions: Original positions
            scale_factor: Scaling factor
            center: Center of scaling

        Returns:
            Scaled positions
        """
        if center is None:
            center = np.mean(positions, axis=0)

        scaled = []
        for pos in positions:
            scaled_pos = center + scale_factor * (pos - center)
            scaled.append(scaled_pos)

        return scaled
