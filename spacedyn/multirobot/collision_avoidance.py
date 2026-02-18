"""Collision avoidance algorithms."""

import numpy as np
from typing import List, Tuple, Callable, Optional
from .multi_robot_system import MultiRobotSystem


class CollisionAvoidance:
    """Collision avoidance for multi-robot systems."""

    @staticmethod
    def check_collision(
        pos1: np.ndarray,
        pos2: np.ndarray,
        radius1: float,
        radius2: float
    ) -> bool:
        """Check if two robots are in collision.

        Args:
            pos1: Position of robot 1 [m]
            pos2: Position of robot 2 [m]
            radius1: Radius of robot 1 [m]
            radius2: Radius of robot 2 [m]

        Returns:
            True if collision detected
        """
        dist = np.linalg.norm(pos1 - pos2)
        return dist < (radius1 + radius2)

    @staticmethod
    def separation_force(
        pos1: np.ndarray,
        pos2: np.ndarray,
        separation_distance: float,
        gain: float = 1.0
    ) -> np.ndarray:
        """Compute separation force between two robots.

        Args:
            pos1: Position of robot 1 [m]
            pos2: Position of robot 2 [m]
            separation_distance: Desired separation distance [m]
            gain: Force gain

        Returns:
            Separation force applied to robot 1
        """
        rel_pos = pos1 - pos2
        dist = np.linalg.norm(rel_pos)

        if dist == 0:
            return np.zeros(3)

        if dist < separation_distance:
            # Repulsive force proportional to overlap
            force = gain * (separation_distance - dist) * rel_pos / dist
        else:
            force = np.zeros(3)

        return force

    @staticmethod
    def velocity_obstacle(
        pos1: np.ndarray,
        vel1: np.ndarray,
        pos2: np.ndarray,
        vel2: np.ndarray,
        radius1: float,
        radius2: float,
        time_horizon: float = 5.0
    ) -> np.ndarray:
        """Compute velocity obstacle avoidance force.

        Based on the Velocity Obstacle (VO) approach.

        Args:
            pos1: Position of robot 1 [m]
            vel1: Velocity of robot 1 [m/s]
            pos2: Position of robot 2 [m]
            vel2: Velocity of robot 2 [m/s]
            radius1: Radius of robot 1 [m]
            radius2: Radius of robot 2 [m]
            time_horizon: Prediction time horizon [s]

        Returns:
            Avoidance velocity command
        """
        rel_pos = pos2 - pos1
        rel_vel = vel2 - vel1
        dist = np.linalg.norm(rel_pos)

        if dist == 0:
            return vel1

        combined_radius = radius1 + radius2

        # Check if collision is possible
        # Collision if: distance at time t < combined_radius
        # |rel_pos + rel_vel * t| < combined_radius

        # Time to closest approach
        t_closest = -np.dot(rel_pos, rel_vel) / np.dot(rel_vel, rel_vel) if np.dot(rel_vel, rel_vel) > 0 else 0

        if t_closest < 0 or t_closest > time_horizon:
            return vel1

        # Distance at closest approach
        dist_closest = np.linalg.norm(rel_pos + rel_vel * t_closest)

        if dist_closest >= combined_radius:
            return vel1

        # Collision predicted - compute avoidance velocity
        # Simplified: rotate velocity away from obstacle
        obstacle_dir = rel_pos / dist
        vel_mag = np.linalg.norm(vel1)

        # Project velocity away from obstacle
        vel_proj = np.dot(vel1, obstacle_dir) * obstacle_dir
        vel_perp = vel1 - vel_proj

        # Add safety margin
        if np.dot(vel1, obstacle_dir) > 0:
            # Moving towards obstacle
            avoidance = vel_perp - 0.5 * obstacle_dir * vel_mag
        else:
            avoidance = vel1

        return avoidance

    @staticmethod
    def orca_control(
        system: MultiRobotSystem,
        robot_radius: float,
        time_horizon: float = 5.0,
        repulsive_gain: float = 2.0
    ) -> np.ndarray:
        """ORCA (Optimal Reciprocal Collision Avoidance) inspired control.

        Args:
            system: Multi-robot system
            robot_radius: Radius of each robot [m]
            time_horizon: Prediction horizon [s]
            repulsive_gain: Repulsive force gain

        Returns:
            Array of velocity modifications for each robot
        """
        n = system.num_robots
        velocity_modifications = []

        for i in range(n):
            # Compute avoidance force from all neighbors
            avoidance_force = np.zeros(3)
            neighbors = system.get_neighbors(i)

            for j in neighbors:
                pos_i = system.robots[i].position
                pos_j = system.robots[j].position
                vel_i = system.robots[i].velocity
                vel_j = system.robots[j].velocity

                # Check for imminent collision
                rel_pos = pos_j - pos_i
                rel_vel = vel_j - vel_i
                dist = np.linalg.norm(rel_pos)

                if dist < 2 * robot_radius * 1.5:  # Safety margin
                    # Separation force
                    force = CollisionAvoidance.separation_force(
                        pos_i, pos_j,
                        separation_distance=2 * robot_radius * 1.5,
                        gain=repulsive_gain
                    )
                    avoidance_force += force

                # Velocity obstacle if approaching
                if np.dot(rel_vel, rel_pos) < 0:  # Approaching
                    vo = CollisionAvoidance.velocity_obstacle(
                        pos_i, vel_i, pos_j, vel_j,
                        robot_radius, robot_radius, time_horizon
                    )
                    avoidance_force += (vo - vel_i) * repulsive_gain

            velocity_modifications.append(avoidance_force)

        return np.array(velocity_modifications)

    @staticmethod
    def potential_field_avoidance(
        system: MultiRobotSystem,
        robot_radius: float,
        repulsive_gain: float = 1.0,
        repulsive_range: float = 20.0
    ) -> np.ndarray:
        """Potential field-based collision avoidance.

        Args:
            system: Multi-robot system
            robot_radius: Radius of each robot [m]
            repulsive_gain: Repulsive force gain
            repulsive_range: Range of repulsive potential [m]

        Returns:
            Array of repulsive forces for each robot
        """
        n = system.num_robots
        repulsive_forces = []

        for i in range(n):
            force = np.zeros(3)
            neighbors = system.get_neighbors(i)

            for j in neighbors:
                pos_i = system.robots[i].position
                pos_j = system.robots[j].position
                dist = np.linalg.norm(pos_j - pos_i)

                safety_distance = 2 * robot_radius

                if dist < repulsive_range and dist > safety_distance:
                    # Repulsive potential: U = 0.5 * k * (1/d - 1/r)^2
                    # Force: F = -dU/dd
                    direction = (pos_i - pos_j) / dist
                    force += repulsive_gain * direction * (1/dist - 1/repulsive_range) / dist**2
                elif dist <= safety_distance:
                    # Strong repulsion if too close
                    direction = (pos_i - pos_j) / dist if dist > 0 else np.array([1, 0, 0])
                    force += repulsive_gain * 10 * direction

            repulsive_forces.append(force)

        return np.array(repulsive_forces)

    @staticmethod
    def check_all_collisions(
        system: MultiRobotSystem,
        robot_radius: float
    ) -> List[Tuple[int, int]]:
        """Check for collisions between all robot pairs.

        Args:
            system: Multi-robot system
            robot_radius: Radius of each robot [m]

        Returns:
            List of (i, j) tuples where collision detected
        """
        collisions = []
        n = system.num_robots

        for i in range(n):
            for j in range(i + 1, n):
                pos_i = system.robots[i].position
                pos_j = system.robots[j].position

                if CollisionAvoidance.check_collision(
                    pos_i, pos_j, robot_radius, robot_radius
                ):
                    collisions.append((i, j))

        return collisions

    @staticmethod
    def predict_collision(
        pos1: np.ndarray,
        vel1: np.ndarray,
        pos2: np.ndarray,
        vel2: np.ndarray,
        radius1: float,
        radius2: float,
        time_horizon: float = 10.0,
        dt: float = 0.1
    ) -> Tuple[bool, float]:
        """Predict if two robots will collide in future.

        Args:
            pos1: Position of robot 1 [m]
            vel1: Velocity of robot 1 [m/s]
            pos2: Position of robot 2 [m]
            vel2: Velocity of robot 2 [m/s]
            radius1: Radius of robot 1 [m]
            radius2: Radius of robot 2 [m]
            time_horizon: Prediction horizon [s]
            dt: Time step for prediction [s]

        Returns:
            Tuple of (collision_detected, time_to_collision)
        """
        t = 0
        while t < time_horizon:
            # Predict positions
            pred_pos1 = pos1 + vel1 * t
            pred_pos2 = pos2 + vel2 * t

            if CollisionAvoidance.check_collision(
                pred_pos1, pred_pos2, radius1, radius2
            ):
                return True, t

            t += dt

        return False, time_horizon

    @staticmethod
    def safe_velocity_command(
        current_vel: np.ndarray,
        desired_vel: np.ndarray,
        avoidance_force: np.ndarray,
        max_accel: float = 1.0
    ) -> np.ndarray:
        """Compute safe velocity command considering avoidance.

        Args:
            current_vel: Current velocity [m/s]
            desired_vel: Desired velocity [m/s]
            avoidance_force: Avoidance force [m/s^2]
            max_accel: Maximum acceleration [m/s^2]

        Returns:
            Safe velocity command [m/s]
        """
        # Desired acceleration
        desired_acc = desired_vel - current_vel

        # Add avoidance
        total_acc = desired_acc + avoidance_force

        # Limit acceleration
        acc_mag = np.linalg.norm(total_acc)
        if acc_mag > max_accel:
            total_acc = total_acc / acc_mag * max_accel

        # New velocity
        new_vel = current_vel + total_acc

        return new_vel
