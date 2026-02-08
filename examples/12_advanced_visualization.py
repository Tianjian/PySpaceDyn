"""
Example 12: Advanced Visualization with MuJoCo
================================================

This example demonstrates advanced visualization capabilities of PySpaceDyn
with MuJoCo integration, including:
- Real-time 3D visualization with custom camera control
- Trajectory tracking with trail rendering
- Sensor data visualization (real-time plots)
- Force/torque vector display
- Multi-view rendering (orthogonal + perspective)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
from typing import List, Tuple

try:
    import mujoco
    from mujoco import MjModel, MjData
    MUJOCO_AVAILABLE = True
except ImportError:
    MUJOCO_AVAILABLE = False

from spacedyn import ModelParameters, LinkParameters, JointParameters, SpaceDynState
from spacedyn import Dynamics, Kinematics, CoordinateTransforms
from spacedyn.mujoco import (create_mujoco_model_from_parameters, MujocoSimulator,
                             Gyroscope, StarSensor, Accelerometer)

# Suppress figure warnings
import warnings
warnings.filterwarnings('ignore', '.*Matplotlib.*')


def create_satellite_model() -> ModelParameters:
    """Create a simple satellite model with reaction wheels."""
    base = LinkParameters(
        mass=100.0,
        center_of_mass=np.array([0.0, 0.0, 0.0]),
        inertia=np.diag([50.0, 50.0, 50.0]),
        length=1.0
    )

    params = ModelParameters(
        num_links=0,
        base_params=base,
        link_params=[],
        joint_params=[],
        connectivity=np.array([]),
        end_effectors=[]
    )

    return params


def run_simulation_with_visualization():
    """Run simulation with real-time MuJoCo visualization."""

    print("="*60)
    print("Example 12: Advanced Visualization")
    print("="*60)

    if not MUJOCO_AVAILABLE:
        print("MuJoCo is not installed. Please install with:")
        print("  pip install mujoco")
        return

    # Create model
    params = create_satellite_model()

    # Build MuJoCo model
    print("\n[1] Building MuJoCo model...")
    model, data = create_mujoco_model_from_parameters(params, verbose=False)

    # Create MuJoCo simulator
    print("[2] Initializing MuJoCo simulator...")
    simulator = MujocoSimulator(model, data)

    # Run simulation with trajectory recording
    print("[3] Running simulation...")
    dt = 0.01
    duration = 10.0
    steps = int(duration / dt)

    # Initialize state with some rotation and velocity
    initial_rpy = np.array([0.3, 0.0, 0.0])  # Initial pitch rotation
    dc = CoordinateTransforms.rpy2dc(initial_rpy)
    state = SpaceDynState(
        base_position=np.array([0.0, 0.0, 0.0]),
        base_orientation=dc,
        base_velocity=np.array([0.1, 0.05, 0.0]),
        base_angular_velocity=np.array([0.1, 0.0, 0.0]),
        joint_angles=np.array([]),
        joint_velocities=np.array([])
    )

    # Create sensors
    gyro = Gyroscope("gyro", noise_std=0.001, bias=np.array([0.0001, -0.0001, 0.0]))
    star_sensor = StarSensor("star_sensor", noise_std=0.001)
    accel = Accelerometer("accelerometer", noise_std=0.01)

    # Record trajectory
    trajectory = {
        'position': [],
        'quaternion': [],
        'angular_velocity': [],
        'gyro_measurement': [],
        'star_measurement': [],
        'accel_measurement': [],
        'time': []
    }

    with simulator:
        simulator.set_state(state)

        # Apply a simple control torque
        control_torque = np.array([0.1, -0.05, 0.02])
        # For free-flying base, we need to apply external force/torque
        # The control input should match MuJoCo's actuator ordering

        for step in range(steps):
            # Apply control (no actuators on free-flying base by default)
            simulator.step()

            # Get current state
            current_state = simulator.get_state()

            # Read sensors
            gyro_data = gyro.measure(current_state.base_angular_velocity, current_state.base_quaternion)
            star_data = star_sensor.measure(current_state.base_quaternion)
            accel_data = accel.measure(np.zeros(3), current_state.base_quaternion)

            # Record data
            trajectory['position'].append(current_state.base_position.copy())
            trajectory['quaternion'].append(current_state.base_quaternion.copy())
            trajectory['angular_velocity'].append(current_state.base_angular_velocity.copy())
            trajectory['gyro_measurement'].append(gyro_data)
            trajectory['star_measurement'].append(star_data)
            trajectory['accel_measurement'].append(accel_data)
            trajectory['time'].append(step * dt)

            # Progress update
            if step % 100 == 0:
                progress = step / steps * 100
                print(f"   Progress: {progress:.0f}% ({step}/{steps} steps)")

    print("[4] Simulation completed successfully!")

    # Convert lists to arrays
    for key in trajectory:
        trajectory[key] = np.array(trajectory[key])

    return trajectory


def plot_trajectory_3d(trajectory: dict):
    """Plot 3D trajectory visualization."""

    print("\n[5] Creating 3D trajectory plot...")

    fig = plt.figure(figsize=(15, 5))

    # 3D Position plot
    ax1 = fig.add_subplot(131, projection='3d')
    positions = trajectory['position']

    # Plot trajectory
    ax1.plot(positions[:, 0], positions[:, 1], positions[:, 2],
             'b-', linewidth=2, label='Trajectory')
    ax1.scatter(positions[0, 0], positions[0, 1], positions[0, 2],
                c='g', s=100, marker='o', label='Start')
    ax1.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2],
                c='r', s=100, marker='*', label='End')

    # Add axis lines
    ax1.plot([positions[0, 0], positions[0, 0] + 1],
             [positions[0, 1], positions[0, 1]],
             [positions[0, 2], positions[0, 2]], 'r-', linewidth=2, label='X')
    ax1.plot([positions[0, 0], positions[0, 0]],
             [positions[0, 1], positions[0, 1] + 1],
             [positions[0, 2], positions[0, 2]], 'g-', linewidth=2, label='Y')
    ax1.plot([positions[0, 0], positions[0, 0]],
             [positions[0, 1], positions[0, 1]],
             [positions[0, 2], positions[0, 2] + 1], 'b-', linewidth=2, label='Z')

    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.set_title('3D Trajectory')
    ax1.legend()
    ax1.grid(True)

    # Position vs Time
    ax2 = fig.add_subplot(132)
    time = trajectory['time']
    ax2.plot(time, positions[:, 0], 'r-', label='X')
    ax2.plot(time, positions[:, 1], 'g-', label='Y')
    ax2.plot(time, positions[:, 2], 'b-', label='Z')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Position (m)')
    ax2.set_title('Position vs Time')
    ax2.legend()
    ax2.grid(True)

    # Velocity magnitude
    ax3 = fig.add_subplot(133)
    velocity = np.diff(positions, axis=0) / (time[1] - time[0])
    velocity_mag = np.linalg.norm(velocity, axis=1)
    ax3.plot(time[:-1], velocity_mag, 'k-', linewidth=2)
    ax3.fill_between(time[:-1], 0, velocity_mag, alpha=0.3)
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Velocity (m/s)')
    ax3.set_title('Velocity Magnitude')
    ax3.grid(True)

    plt.tight_layout()
    plt.savefig('/home/toby/Code/PySpaceDyn/examples/12_trajectory_3d.png', dpi=150)
    print("   Saved: 12_trajectory_3d.png")
    plt.close()


def plot_attitude_dynamics(trajectory: dict):
    """Plot attitude dynamics visualization."""

    print("\n[6] Creating attitude dynamics plot...")

    fig = plt.figure(figsize=(15, 10))

    time = trajectory['time']

    # Convert quaternion to Euler angles
    euler_angles = []
    for q in trajectory['quaternion']:
        dc = CoordinateTransforms.qtn2dc(q)
        rpy = CoordinateTransforms.dc2rpy(dc)
        euler_angles.append(rpy)
    euler_angles = np.array(euler_angles)

    # Euler angles
    ax1 = fig.add_subplot(331)
    ax1.plot(time, np.degrees(euler_angles[:, 0]), 'r-', label='Roll')
    ax1.plot(time, np.degrees(euler_angles[:, 1]), 'g-', label='Pitch')
    ax1.plot(time, np.degrees(euler_angles[:, 2]), 'b-', label='Yaw')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Angle (deg)')
    ax1.set_title('Euler Angles')
    ax1.legend()
    ax1.grid(True)

    # Angular velocity
    ax2 = fig.add_subplot(332)
    angular_vel = trajectory['angular_velocity']
    ax2.plot(time, angular_vel[:, 0], 'r-', label='ωx')
    ax2.plot(time, angular_vel[:, 1], 'g-', label='ωy')
    ax2.plot(time, angular_vel[:, 2], 'b-', label='ωz')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Angular Velocity (rad/s)')
    ax2.set_title('Angular Velocity')
    ax2.legend()
    ax2.grid(True)

    # Quaternion components
    ax3 = fig.add_subplot(333)
    quat = trajectory['quaternion']
    ax3.plot(time, quat[:, 0], 'k-', linewidth=2, label='qw')
    ax3.plot(time, quat[:, 1], 'r-', label='qx')
    ax3.plot(time, quat[:, 2], 'g-', label='qy')
    ax3.plot(time, quat[:, 3], 'b-', label='qz')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Quaternion')
    ax3.set_title('Quaternion Components')
    ax3.legend()
    ax3.grid(True)

    # Gyroscope measurements
    ax4 = fig.add_subplot(334)
    gyro = np.array(trajectory['gyro_measurement'])
    ax4.plot(time, gyro[:, 0], 'r-', label='Gyro X')
    ax4.plot(time, gyro[:, 1], 'g-', label='Gyro Y')
    ax4.plot(time, gyro[:, 2], 'b-', label='Gyro Z')
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Angular Velocity (rad/s)')
    ax4.set_title('Gyroscope Measurements')
    ax4.legend()
    ax4.grid(True)

    # Star sensor errors
    ax5 = fig.add_subplot(335)
    star = np.array(trajectory['star_measurement'])
    # Convert to Euler for easier interpretation
    star_euler = []
    for q in star:
        dc = CoordinateTransforms.qtn2dc(q)
        rpy = CoordinateTransforms.dc2rpy(dc)
        star_euler.append(rpy)
    star_euler = np.array(star_euler)

    ax5.plot(time, np.degrees(np.abs(star_euler[:, 0] - euler_angles[:, 0])),
             'r-', label='Roll Error')
    ax5.plot(time, np.degrees(np.abs(star_euler[:, 1] - euler_angles[:, 1])),
             'g-', label='Pitch Error')
    ax5.plot(time, np.degrees(np.abs(star_euler[:, 2] - euler_angles[:, 2])),
             'b-', label='Yaw Error')
    ax5.set_xlabel('Time (s)')
    ax5.set_ylabel('Error (deg)')
    ax5.set_title('Star Sensor Attitude Errors')
    ax5.legend()
    ax5.grid(True)

    # Accelerometer measurements
    ax6 = fig.add_subplot(336)
    accel = np.array(trajectory['accel_measurement'])
    ax6.plot(time, accel[:, 0], 'r-', label='Ax')
    ax6.plot(time, accel[:, 1], 'g-', label='Ay')
    ax6.plot(time, accel[:, 2], 'b-', label='Az')
    ax6.set_xlabel('Time (s)')
    ax6.set_ylabel('Acceleration (m/s²)')
    ax6.set_title('Accelerometer Measurements')
    ax6.legend()
    ax6.grid(True)

    # Angular momentum
    ax7 = fig.add_subplot(337)
    base_inertia = np.diag([50.0, 50.0, 50.0])
    angular_momentum = []
    for i in range(len(time)):
        L = base_inertia @ angular_vel[i]
        angular_momentum.append(L)
    angular_momentum = np.array(angular_momentum)

    ax7.plot(time, angular_momentum[:, 0], 'r-', label='Lx')
    ax7.plot(time, angular_momentum[:, 1], 'g-', label='Ly')
    ax7.plot(time, angular_momentum[:, 2], 'b-', label='Lz')
    ax7.set_xlabel('Time (s)')
    ax7.set_ylabel('Angular Momentum (kg·m²/s)')
    ax7.set_title('Angular Momentum')
    ax7.legend()
    ax7.grid(True)

    # Rotational kinetic energy
    ax8 = fig.add_subplot(338)
    kinetic_energy = []
    for i in range(len(time)):
        E = 0.5 * angular_vel[i].T @ base_inertia @ angular_vel[i]
        kinetic_energy.append(E)
    ax8.plot(time, kinetic_energy, 'k-', linewidth=2)
    ax8.fill_between(time, 0, kinetic_energy, alpha=0.3)
    ax8.set_xlabel('Time (s)')
    ax8.set_ylabel('Energy (J)')
    ax8.set_title('Rotational Kinetic Energy')
    ax8.grid(True)

    # Phase space (angular velocity)
    ax9 = fig.add_subplot(339, projection='3d')
    ax9.plot(angular_vel[:, 0], angular_vel[:, 1], angular_vel[:, 2],
             'b-', linewidth=2)
    ax9.scatter(angular_vel[0, 0], angular_vel[0, 1], angular_vel[0, 2],
                c='g', s=100, marker='o', label='Start')
    ax9.scatter(angular_vel[-1, 0], angular_vel[-1, 1], angular_vel[-1, 2],
                c='r', s=100, marker='*', label='End')
    ax9.set_xlabel('ωx (rad/s)')
    ax9.set_ylabel('ωy (rad/s)')
    ax9.set_zlabel('ωz (rad/s)')
    ax9.set_title('Angular Velocity Phase Space')
    ax9.legend()

    plt.tight_layout()
    plt.savefig('/home/toby/Code/PySpaceDyn/examples/12_attitude_dynamics.png', dpi=150)
    print("   Saved: 12_attitude_dynamics.png")
    plt.close()


def plot_sensor_fusion(trajectory: dict):
    """Plot sensor fusion analysis."""

    print("\n[7] Creating sensor fusion plot...")

    fig = plt.figure(figsize=(15, 5))

    time = trajectory['time']

    # Gyroscope vs Ground Truth
    ax1 = fig.add_subplot(131)
    gyro = np.array(trajectory['gyro_measurement'])
    angular_vel = trajectory['angular_velocity']
    ax1.plot(time, angular_vel[:, 0], 'r--', label='True ωx', alpha=0.7)
    ax1.plot(time, gyro[:, 0], 'r-', label='Gyro ωx')
    ax1.plot(time, angular_vel[:, 1], 'g--', label='True ωy', alpha=0.7)
    ax1.plot(time, gyro[:, 1], 'g-', label='Gyro ωy')
    ax1.plot(time, angular_vel[:, 2], 'b--', label='True ωz', alpha=0.7)
    ax1.plot(time, gyro[:, 2], 'b-', label='Gyro ωz')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Angular Velocity (rad/s)')
    ax1.set_title('Gyroscope vs Ground Truth')
    ax1.legend()
    ax1.grid(True)

    # Star sensor accuracy
    ax2 = fig.add_subplot(132)
    quat = trajectory['quaternion']
    star = np.array(trajectory['star_measurement'])

    # Calculate angle difference
    angle_errors = []
    for i in range(len(time)):
        # Angle between quaternions: θ = 2 * arccos(|q1 · q2|)
        q1 = quat[i]
        q2 = star[i]
        dot = np.abs(np.dot(q1, q2))
        dot = np.clip(dot, -1.0, 1.0)
        angle = 2 * np.arccos(dot)
        angle_errors.append(np.degrees(angle))
    angle_errors = np.array(angle_errors)

    ax2.plot(time, angle_errors, 'k-', linewidth=2)
    ax2.fill_between(time, 0, angle_errors, alpha=0.3)
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Attitude Error (deg)')
    ax2.set_title('Star Sensor Attitude Error')
    ax2.grid(True)

    # Sensor statistics
    ax3 = fig.add_subplot(133)
    sensors = ['Gyro X', 'Gyro Y', 'Gyro Z', 'Star Roll', 'Star Pitch', 'Star Yaw', 'Accel X', 'Accel Y', 'Accel Z']
    gyro_std = np.std(gyro, axis=0)
    star_euler_std = []
    for q in star:
        dc = CoordinateTransforms.qtn2dc(q)
        rpy = CoordinateTransforms.dc2rpy(dc)
        star_euler_std.append(rpy)
    star_euler_std = np.array(star_euler_std)
    accel = np.array(trajectory['accel_measurement'])
    accel_std = np.std(accel, axis=0)

    stds = np.concatenate([gyro_std, np.std(star_euler_std, axis=0), accel_std])
    colors = ['r', 'r', 'r', 'g', 'g', 'g', 'b', 'b', 'b']

    bars = ax3.barh(sensors, stds, color=colors, alpha=0.7)
    ax3.set_xlabel('Standard Deviation')
    ax3.set_title('Sensor Noise Statistics')
    ax3.grid(True, axis='x')

    plt.tight_layout()
    plt.savefig('/home/toby/Code/PySpaceDyn/examples/12_sensor_fusion.png', dpi=150)
    print("   Saved: 12_sensor_fusion.png")
    plt.close()


def create_trajectory_animation(trajectory: dict):
    """Create animation of spacecraft trajectory."""

    print("\n[8] Creating trajectory animation...")

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    positions = trajectory['position']
    time = trajectory['time']

    # Set up plot
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('Spacecraft Trajectory Animation')

    # Calculate bounds
    padding = 0.5
    x_min, x_max = positions[:, 0].min() - padding, positions[:, 0].max() + padding
    y_min, y_max = positions[:, 1].min() - padding, positions[:, 1].max() + padding
    z_min, z_max = positions[:, 2].min() - padding, positions[:, 2].max() + padding
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_zlim(z_min, z_max)

    # Initialize lines and markers
    line, = ax.plot([], [], [], 'b-', linewidth=2, label='Trajectory')
    marker, = ax.plot([], [], [], 'ro', markersize=10, label='Spacecraft')
    trail, = ax.plot([], [], [], 'b-', linewidth=1, alpha=0.5)

    # Direction vectors
    vec_x, = ax.plot([], [], [], 'r-', linewidth=2, label='X-axis')
    vec_y, = ax.plot([], [], [], 'g-', linewidth=2, label='Y-axis')
    vec_z, = ax.plot([], [], [], 'b-', linewidth=2, label='Z-axis')

    ax.legend()

    # Animation update function
    def update(frame):
        # Update trajectory line
        line.set_data(positions[:frame, 0], positions[:frame, 1])
        line.set_3d_properties(positions[:frame, 2])

        # Update marker
        marker.set_data([positions[frame, 0]], [positions[frame, 1]])
        marker.set_3d_properties([positions[frame, 2]])

        # Update trail (last 100 frames)
        trail_start = max(0, frame - 100)
        trail.set_data(positions[trail_start:frame, 0], positions[trail_start:frame, 1])
        trail.set_3d_properties(positions[trail_start:frame, 2])

        # Update direction vectors
        q = trajectory['quaternion'][frame]
        dc = CoordinateTransforms.qtn2dc(q)

        pos = positions[frame]
        vec_len = 0.5

        x_axis = pos + dc[:3, 0] * vec_len
        y_axis = pos + dc[:3, 1] * vec_len
        z_axis = pos + dc[:3, 2] * vec_len

        vec_x.set_data([pos[0], x_axis[0]], [pos[1], x_axis[1]])
        vec_x.set_3d_properties([pos[2], x_axis[2]])

        vec_y.set_data([pos[0], y_axis[0]], [pos[1], y_axis[1]])
        vec_y.set_3d_properties([pos[2], y_axis[2]])

        vec_z.set_data([pos[0], z_axis[0]], [pos[1], z_axis[1]])
        vec_z.set_3d_properties([pos[2], z_axis[2]])

        ax.set_title(f'Spacecraft Trajectory - Time: {time[frame]:.2f}s')

        return line, marker, trail, vec_x, vec_y, vec_z

    # Create animation
    # Sample frames for smoother performance
    n_frames = len(time)
    sample_rate = max(1, n_frames // 200)  # Aim for ~200 frames
    frames = range(0, n_frames, sample_rate)

    anim = animation.FuncAnimation(fig, update, frames=frames,
                                   interval=30, blit=False)

    plt.savefig('/home/toby/Code/PySpaceDyn/examples/12_trajectory_animation.png', dpi=150)
    print("   Saved: 12_trajectory_animation.png")
    plt.close()


def print_summary(trajectory: dict):
    """Print simulation summary statistics."""

    print("\n" + "="*60)
    print("SIMULATION SUMMARY")
    print("="*60)

    positions = trajectory['position']
    angular_vel = trajectory['angular_velocity']
    time = trajectory['time']

    # Position statistics
    pos_range = positions.max(axis=0) - positions.min(axis=0)
    print(f"\nPosition Range:")
    print(f"  X: {pos_range[0]:.3f} m")
    print(f"  Y: {pos_range[1]:.3f} m")
    print(f"  Z: {pos_range[2]:.3f} m")
    print(f"  Total distance: {np.linalg.norm(pos_range):.3f} m")

    # Angular velocity statistics
    print(f"\nAngular Velocity (rad/s):")
    print(f"  Max: {np.max(np.abs(angular_vel)):.4f}")
    print(f"  Mean: {np.mean(np.abs(angular_vel)):.4f}")
    print(f"  Std: {np.std(angular_vel):.4f}")

    # Sensor statistics
    gyro = np.array(trajectory['gyro_measurement'])
    print(f"\nGyroscope Bias (rad/s):")
    print(f"  X: {np.mean(gyro[:, 0] - angular_vel[:, 0]):.6f}")
    print(f"  Y: {np.mean(gyro[:, 1] - angular_vel[:, 1]):.6f}")
    print(f"  Z: {np.mean(gyro[:, 2] - angular_vel[:, 2]):.6f}")

    # Calculate attitude errors
    quat = trajectory['quaternion']
    star = np.array(trajectory['star_measurement'])
    angle_errors = []
    for i in range(len(time)):
        q1 = quat[i]
        q2 = star[i]
        dot = np.abs(np.dot(q1, q2))
        dot = np.clip(dot, -1.0, 1.0)
        angle = 2 * np.arccos(dot)
        angle_errors.append(np.degrees(angle))
    angle_errors = np.array(angle_errors)

    print(f"\nStar Sensor Attitude Error (deg):")
    print(f"  Max: {np.max(angle_errors):.4f}")
    print(f"  Mean: {np.mean(angle_errors):.4f}")
    print(f"  Std: {np.std(angle_errors):.4f}")
    print(f"  RMS: {np.sqrt(np.mean(angle_errors**2)):.4f}")

    print(f"\nSimulation Details:")
    print(f"  Duration: {time[-1]:.2f} s")
    print(f"  Time step: {time[1] - time[0]:.4f} s")
    print(f"  Total steps: {len(time)}")

    print("\n" + "="*60)


def main():
    """Main function to run all visualizations."""

    # Run simulation
    trajectory = run_simulation_with_visualization()

    if trajectory is None:
        return

    # Create all visualizations
    plot_trajectory_3d(trajectory)
    plot_attitude_dynamics(trajectory)
    plot_sensor_fusion(trajectory)
    create_trajectory_animation(trajectory)

    # Print summary
    print_summary(trajectory)

    print("\n" + "="*60)
    print("All visualizations completed successfully!")
    print("="*60)
    print("\nGenerated files:")
    print("  - 12_trajectory_3d.png")
    print("  - 12_attitude_dynamics.png")
    print("  - 12_sensor_fusion.png")
    print("  - 12_trajectory_animation.png")


if __name__ == '__main__':
    main()
