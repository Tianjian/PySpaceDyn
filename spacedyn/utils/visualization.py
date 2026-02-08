"""Visualization utilities."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from typing import List, Optional
from spacedyn.models import SpaceDynState


def plot_trajectory(
    positions: np.ndarray,
    title: str = "Trajectory",
    labels: Optional[List[str]] = None
):
    """Plot a trajectory in 3D.

    Args:
        positions: (N, 3) array of positions
        title: Plot title
        labels: Labels for x, y, z axes
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', linewidth=2)
    ax.scatter(positions[0, 0], positions[0, 1], positions[0, 2], 'g*', s=100, label='Start')
    ax.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2], 'r*', s=100, label='End')

    if labels is None:
        labels = ['X [m]', 'Y [m]', 'Z [m]']

    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.set_zlabel(labels[2])
    ax.set_title(title)
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    return fig, ax


def plot_attitude(orientations: List[np.ndarray], time: Optional[np.ndarray] = None):
    """Plot attitude angles over time.

    Args:
        orientations: List of 3x3 orientation matrices
        time: Time vector (optional)
    """
    n = len(orientations)

    if time is None:
        time = np.arange(n)

    # Convert to RPY angles
    rpy = np.zeros((n, 3))
    from spacedyn.dynamics import CoordinateTransforms
    for i, ori in enumerate(orientations):
        rpy[i] = CoordinateTransforms.dc2rpy(ori)

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    labels = ['Roll [rad]', 'Pitch [rad]', 'Yaw [rad]']
    titles = ['Roll', 'Pitch', 'Yaw']

    for i in range(3):
        axes[i].plot(time, rpy[:, i], 'b-', linewidth=2)
        axes[i].set_ylabel(labels[i])
        axes[i].set_title(titles[i])
        axes[i].grid(True)

    axes[-1].set_xlabel('Time [s]')

    plt.tight_layout()
    return fig, axes


def plot_joint_angles(joint_angles: np.ndarray, time: Optional[np.ndarray] = None):
    """Plot joint angles over time.

    Args:
        joint_angles: (N, num_joints) array of joint angles
        time: Time vector (optional)
    """
    n, num_joints = joint_angles.shape

    if time is None:
        time = np.arange(n)

    fig, ax = plt.subplots(figsize=(12, 6))

    for i in range(num_joints):
        ax.plot(time, joint_angles[:, i], label=f'Joint {i+1}', linewidth=2)

    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Joint Angle [rad]')
    ax.set_title('Joint Angles')
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    return fig, ax


def plot_state_comparison(
    time: np.ndarray,
    states_1: np.ndarray,
    states_2: np.ndarray,
    labels: Optional[List[str]] = None
):
    """Compare two state trajectories.

    Args:
        time: Time vector
        states_1: First state trajectory (N, state_dim)
        states_2: Second state trajectory (N, state_dim)
        labels: Labels for the two trajectories
    """
    if labels is None:
        labels = ['Trajectory 1', 'Trajectory 2']

    n_states = states_1.shape[1]
    n_cols = min(4, n_states)
    n_rows = (n_states + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4*n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i in range(n_states):
        axes[i].plot(time, states_1[:, i], label=labels[0], linewidth=2)
        axes[i].plot(time, states_2[:, i], '--', label=labels[1], linewidth=2)
        axes[i].set_xlabel('Time [s]')
        axes[i].set_ylabel(f'State {i+1}')
        axes[i].set_title(f'State {i+1}')
        axes[i].legend()
        axes[i].grid(True)

    # Hide unused subplots
    for i in range(n_states, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    return fig, axes


def animate_simulation(
    states: List[SpaceDynState],
    positions: Optional[np.ndarray] = None,
    interval: int = 20
):
    """Create animation from simulation states.

    Args:
        states: List of SpaceDynState objects
        positions: Optional (N, 3) array of positions to animate
        interval: Animation interval in ms

    Returns:
        FuncAnimation: Animation object
    """
    if positions is None:
        # Extract base positions from states
        positions = np.array([s.base_position for s in states])

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Set plot limits
    x_min, x_max = positions[:, 0].min(), positions[:, 0].max()
    y_min, y_max = positions[:, 1].min(), positions[:, 1].max()
    z_min, z_max = positions[:, 2].min(), positions[:, 2].max()

    margin = 0.1 * max(x_max - x_min, y_max - y_min, z_max - z_min)
    ax.set_xlim(x_min - margin, x_max + margin)
    ax.set_ylim(y_min - margin, y_max + margin)
    ax.set_zlim(z_min - margin, z_max + margin)

    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Z [m]')
    ax.set_title('Simulation Animation')

    # Initialize trajectory line
    line, = ax.plot([], [], [], 'b-', linewidth=1)
    point, = ax.plot([], [], [], 'ro', markersize=8)

    def init():
        line.set_data([], [])
        line.set_3d_properties([])
        point.set_data([], [])
        point.set_3d_properties([])
        return line, point

    def update(frame):
        # Update trajectory up to current frame
        line.set_data(positions[:frame+1, 0], positions[:frame+1, 1])
        line.set_3d_properties(positions[:frame+1, 2])

        # Update current position point
        point.set_data([positions[frame, 0]], [positions[frame, 1]])
        point.set_3d_properties([positions[frame, 2]])

        return line, point

    anim = FuncAnimation(
        fig, update, frames=len(positions),
        init_func=init, interval=interval, blit=True
    )

    return anim


def plot_energy(
    time: np.ndarray,
    kinetic_energy: np.ndarray,
    potential_energy: Optional[np.ndarray] = None,
    total_energy: Optional[np.ndarray] = None
):
    """Plot energy over time.

    Args:
        time: Time vector
        kinetic_energy: Kinetic energy over time
        potential_energy: Potential energy over time (optional)
        total_energy: Total energy over time (optional)
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(time, kinetic_energy, 'b-', label='Kinetic Energy', linewidth=2)

    if potential_energy is not None:
        ax.plot(time, potential_energy, 'r-', label='Potential Energy', linewidth=2)

    if total_energy is None and potential_energy is not None:
        total_energy = kinetic_energy + potential_energy

    if total_energy is not None:
        ax.plot(time, total_energy, 'k--', label='Total Energy', linewidth=2)

    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Energy [J]')
    ax.set_title('Energy Over Time')
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    return fig, ax


def plot_phase_portrait(
    q: np.ndarray,
    qd: np.ndarray,
    title: str = "Phase Portrait"
):
    """Plot phase portrait (angle vs velocity).

    Args:
        q: Joint angles over time
        qd: Joint velocities over time
        title: Plot title
    """
    num_joints = q.shape[1]

    fig, axes = plt.subplots(1, num_joints, figsize=(6*num_joints, 6))
    if num_joints == 1:
        axes = [axes]

    for i in range(num_joints):
        axes[i].plot(q[:, i], qd[:, i], 'b-', linewidth=1, alpha=0.7)
        axes[i].scatter(q[0, i], qd[0, i], 'g*', s=100, label='Start')
        axes[i].scatter(q[-1, i], qd[-1, i], 'r*', s=100, label='End')
        axes[i].set_xlabel(f'Joint {i+1} Angle [rad]')
        axes[i].set_ylabel(f'Joint {i+1} Velocity [rad/s]')
        axes[i].set_title(f'{title} - Joint {i+1}')
        axes[i].legend()
        axes[i].grid(True)

    plt.tight_layout()
    return fig, axes
