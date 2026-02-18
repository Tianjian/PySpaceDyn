"""Task allocation algorithms."""

import numpy as np
from typing import List, Dict, Tuple, Callable, Optional
from dataclasses import dataclass


@dataclass
class Task:
    """Represents a task to be allocated.

    Attributes:
        id: Task identifier
        position: Task location [m]
        deadline: Task deadline [s]
        priority: Task priority (higher = more important)
        required_robots: Number of robots required
        skills: Required skills (list of strings)
    """
    id: int
    position: np.ndarray
    deadline: float
    priority: float
    required_robots: int
    skills: List[str] = None

    def __post_init__(self):
        if self.skills is None:
            self.skills = []


@dataclass
class RobotCapabilities:
    """Capabilities of a robot.

    Attributes:
        id: Robot identifier
        position: Robot position [m]
        skills: Available skills
        max_tasks: Maximum number of concurrent tasks
        speed: Maximum speed [m/s]
    """
    id: int
    position: np.ndarray
    skills: List[str]
    max_tasks: int = 1
    speed: float = 1.0


class TaskAllocation:
    """Task allocation for multi-robot systems."""

    @staticmethod
    def compute_cost_matrix(
        robots: List[RobotCapabilities],
        tasks: List[Task]
    ) -> np.ndarray:
        """Compute cost matrix for task allocation.

        Cost includes distance and priority considerations.

        Args:
            robots: List of robot capabilities
            tasks: List of tasks

        Returns:
            Cost matrix [num_robots, num_tasks]
        """
        n_robots = len(robots)
        n_tasks = len(tasks)
        cost_matrix = np.full((n_robots, n_tasks), np.inf)

        for i, robot in enumerate(robots):
            for j, task in enumerate(tasks):
                # Check skill compatibility
                if not TaskAllocation._check_skills(robot.skills, task.skills):
                    continue

                # Distance cost
                dist = np.linalg.norm(robot.position - task.position)

                # Time cost (distance / speed)
                time_cost = dist / robot.speed

                # Priority cost (lower priority = higher cost)
                priority_cost = 1.0 / (task.priority + 0.1)

                # Deadline cost
                deadline_cost = 0.0
                if time_cost > task.deadline:
                    deadline_cost = 100.0  # Large penalty for missing deadline

                # Total cost
                cost_matrix[i, j] = time_cost + priority_cost + deadline_cost

        return cost_matrix

    @staticmethod
    def _check_skills(robot_skills: List[str], required_skills: List[str]) -> bool:
        """Check if robot has required skills.

        Args:
            robot_skills: Skills robot has
            required_skills: Skills required by task

        Returns:
            True if robot has all required skills
        """
        for skill in required_skills:
            if skill not in robot_skills:
                return False
        return True

    @staticmethod
    def hungarian_algorithm(cost_matrix: np.ndarray) -> Tuple[List[int], float]:
        """Solve assignment problem using Hungarian algorithm.

        Args:
            cost_matrix: Cost matrix [n, m]

        Returns:
            Tuple of (assignment, total_cost)
        """
        from scipy.optimize import linear_sum_assignment

        # Handle rectangular matrices
        n, m = cost_matrix.shape

        # Pad with zeros if needed
        if n != m:
            max_dim = max(n, m)
            padded = np.full((max_dim, max_dim), 0.0)
            padded[:n, :m] = cost_matrix
            cost_matrix = padded

        # Solve assignment problem
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        # Filter out padded assignments
        assignment = [-1] * n
        total_cost = 0.0

        for i, j in zip(row_ind, col_ind):
            if i < n and j < m:
                assignment[i] = j
                if cost_matrix[i, j] < np.inf:
                    total_cost += cost_matrix[i, j]

        return assignment, total_cost

    @staticmethod
    def greedy_assignment(
        robots: List[RobotCapabilities],
        tasks: List[Task]
    ) -> Dict[int, int]:
        """Greedy task assignment.

        Assigns tasks to robots in order of priority.

        Args:
            robots: List of robot capabilities
            tasks: List of tasks

        Returns:
            Dictionary mapping robot_id -> task_id
        """
        # Sort tasks by priority (descending)
        sorted_tasks = sorted(tasks, key=lambda t: t.priority, reverse=True)

        assignment = {}
        assigned_tasks = set()
        robot_task_counts = {r.id: 0 for r in robots}

        for task in sorted_tasks:
            if task.id in assigned_tasks:
                continue

            # Find best robot for this task
            best_robot = None
            best_cost = np.inf

            for robot in robots:
                # Check if robot has capacity
                if robot_task_counts[robot.id] >= robot.max_tasks:
                    continue

                # Check skills
                if not TaskAllocation._check_skills(robot.skills, task.skills):
                    continue

                # Compute cost
                dist = np.linalg.norm(robot.position - task.position)
                cost = dist / robot.speed

                if cost < best_cost:
                    best_cost = cost
                    best_robot = robot

            if best_robot is not None:
                assignment[best_robot.id] = task.id
                assigned_tasks.add(task.id)
                robot_task_counts[best_robot.id] += 1

        return assignment

    @staticmethod
    def consensus_bidding(
        robots: List[RobotCapabilities],
        tasks: List[Task],
        max_iterations: int = 100
    ) -> Dict[int, int]:
        """Consensus-based bundle algorithm (CBA).

        Decentralized task allocation using consensus.

        Args:
            robots: List of robot capabilities
            tasks: List of tasks
            max_iterations: Maximum number of iterations

        Returns:
            Dictionary mapping robot_id -> task_id
        """
        # Initialize assignments
        assignment = {}
        available_tasks = set(t.id for t in tasks)

        # Simple consensus: iterate until convergence
        for _ in range(max_iterations):
            changed = False

            for robot in robots:
                if robot.id in assignment:
                    continue

                # Find best task
                best_task = None
                best_cost = np.inf

                for task in tasks:
                    if task.id not in available_tasks:
                        continue

                    if not TaskAllocation._check_skills(robot.skills, task.skills):
                        continue

                    dist = np.linalg.norm(robot.position - task.position)
                    cost = dist / robot.speed

                    if cost < best_cost:
                        best_cost = cost
                        best_task = task

                if best_task is not None:
                    assignment[robot.id] = best_task.id
                    available_tasks.remove(best_task.id)
                    changed = True

            if not changed:
                break

        return assignment

    @staticmethod
    def auction_algorithm(
        robots: List[RobotCapabilities],
        tasks: List[Task],
        epsilon: float = 0.1
    ) -> Dict[int, int]:
        """Auction algorithm for task allocation.

        Args:
            robots: List of robot capabilities
            tasks: List of tasks
            epsilon: Bidding increment

        Returns:
            Dictionary mapping robot_id -> task_id
        """
        n_robots = len(robots)
        n_tasks = len(tasks)

        # Initialize
        assignment = {r.id: -1 for r in robots}
        task_assigned = {t.id: False for t in tasks}
        prices = {t.id: 0.0 for t in tasks}

        # Main loop
        iteration = 0
        max_iterations = n_robots * n_tasks * 10

        while iteration < max_iterations:
            iteration += 1

            # Check if all robots assigned
            if all(a >= 0 for a in assignment.values()):
                break

            # Find unassigned robot
            unassigned_robot = None
            for robot in robots:
                if assignment[robot.id] < 0:
                    unassigned_robot = robot
                    break

            if unassigned_robot is None:
                break

            # Find best task for this robot
            best_task = None
            best_value = -np.inf
            second_best_value = -np.inf

            for task in tasks:
                if not TaskAllocation._check_skills(unassigned_robot.skills, task.skills):
                    continue

                dist = np.linalg.norm(unassigned_robot.position - task.position)
                value = -dist / unassigned_robot.speed - prices[task.id]

                if value > best_value:
                    second_best_value = best_value
                    best_value = value
                    best_task = task
                elif value > second_best_value:
                    second_best_value = value

            if best_task is None:
                # No suitable task found
                continue

            # Bidding
            if second_best_value > -np.inf:
                bid = second_best_value - best_value + epsilon
            else:
                bid = epsilon

            # Update price
            prices[best_task.id] += bid

            # Reassign if task was assigned
            if task_assigned[best_task.id]:
                # Find previous assignee
                for robot in robots:
                    if assignment[robot.id] == best_task.id:
                        assignment[robot.id] = -1
                        break

            # Assign task to robot
            assignment[unassigned_robot.id] = best_task.id
            task_assigned[best_task.id] = True

        return assignment

    @staticmethod
    def coalition_formation(
        robots: List[RobotCapabilities],
        tasks: List[Task]
    ) -> Dict[int, List[int]]:
        """Form coalitions for multi-robot tasks.

        Args:
            robots: List of robot capabilities
            tasks: List of tasks

        Returns:
            Dictionary mapping task_id -> [robot_ids]
        """
        coalitions = {}
        available_robots = set(r.id for r in robots)

        # Sort tasks by priority
        sorted_tasks = sorted(tasks, key=lambda t: t.priority, reverse=True)

        for task in sorted_tasks:
            if task.required_robots == 1:
                # Single robot task
                best_robot = None
                best_cost = np.inf

                for robot in robots:
                    if robot.id not in available_robots:
                        continue

                    if not TaskAllocation._check_skills(robot.skills, task.skills):
                        continue

                    dist = np.linalg.norm(robot.position - task.position)
                    cost = dist / robot.speed

                    if cost < best_cost:
                        best_cost = cost
                        best_robot = robot

                if best_robot is not None:
                    coalitions[task.id] = [best_robot.id]
                    available_robots.remove(best_robot.id)

            else:
                # Multi-robot task
                needed = task.required_robots
                coalition = []

                for robot in robots:
                    if len(coalition) >= needed:
                        break

                    if robot.id not in available_robots:
                        continue

                    if not TaskAllocation._check_skills(robot.skills, task.skills):
                        continue

                    coalition.append(robot.id)

                if len(coalition) >= task.required_robots:
                    coalitions[task.id] = coalition[:task.required_robots]
                    for robot_id in coalition[:task.required_robots]:
                        available_robots.remove(robot_id)

        return coalitions

    @staticmethod
    def dynamic_reallocation(
        robots: List[RobotCapabilities],
        tasks: List[Task],
        current_assignment: Dict[int, int],
        new_tasks: List[Task]
    ) -> Dict[int, int]:
        """Handle dynamic task addition and reallocation.

        Args:
            robots: List of robot capabilities
            tasks: All current tasks
            current_assignment: Current assignment
            new_tasks: New tasks that appeared

        Returns:
            Updated assignment dictionary
        """
        # Copy current assignment
        updated = current_assignment.copy()

        # Add new tasks
        all_tasks = tasks + new_tasks

        # Use greedy for simplicity (could be more sophisticated)
        new_assignment = TaskAllocation.greedy_assignment(robots, all_tasks)

        return new_assignment
