"""
Example 10: Attitude Estimation with Sensors

This example demonstrates attitude estimation using multiple sensors.
It shows how to:
1. Simulate spacecraft attitude dynamics
2. Use star sensor and gyroscope for attitude estimation
3. Implement a complementary filter for sensor fusion
4. Compare estimated attitude with ground truth

Author: PySpaceDyn Team
Date: 2026
"""

import numpy as np
import matplotlib.pyplot as plt

from spacedyn.models import SpaceDynState, ModelParameters, LinkParameters
from spacedyn.dynamics import Dynamics
from spacedyn.mujoco.sensors import Gyroscope, StarSensor, Accelerometer


def create_spacecraft_model():
    """Create a simple spacecraft model."""
    base = LinkParameters(
        mass=100.0,
        inertia=np.diag([10.0, 15.0, 20.0]),
        center_of_mass=np.array([0.0, 0.0, 0.0]),
        length=1.0
    )
    
    lp = ModelParameters(
        num_links=0,
        link_params=[],
        joint_params=[],
        connectivity=np.array([]),
        end_effectors=[],
        base_params=base
    )
    return lp


def simulate_attitude_dynamics(lp: ModelParameters, duration: float, dt: float):
    """
    Simulate spacecraft attitude dynamics with disturbances.
    
    Args:
        lp: Model parameters
        duration: Simulation duration (s)
        dt: Time step (s)
        
    Returns:
        Dictionary with simulation data
    """
    n_steps = int(duration / dt)
    
    # Initialize state
    sv = SpaceDynState()
    sv.initialize(lp.num_links, lp.num_joints)
    
    # Set initial attitude (some rotation)
    sv.base_quaternion = np.array([0.9659, 0.0, 0.2588, 0.0])  # 30° offset
    sv.base_angular_velocity = np.array([0.01, 0.02, 0.005])
    
    # Storage
    times = []
    quaternions = []
    angular_velocities = []
    
    # Simulate
    gravity = np.array([0.0, 0.0, 0.0])
    
    for i in range(n_steps):
        # Store data
        times.append(i * dt)
        quaternions.append(sv.base_quaternion.copy())
        angular_velocities.append(sv.base_angular_velocity.copy())
        
        # Add random disturbance torque
        if i % 100 == 0:
            disturbance = np.random.randn(3) * 0.001
            # Apply to angular velocity (simplified)
            sv.base_angular_velocity += disturbance * dt / lp.base_params.mass
        
        # Integrate dynamics
        sv = Dynamics.f_dyn_rk(lp, sv, dt, gravity)
    
    return {
        'times': np.array(times),
        'quaternions': np.array(quaternions),
        'angular_velocities': np.array(angular_velocities)
    }


def complementary_filter_attitude_estimation(
    gyro_data: np.ndarray,
    star_data: np.ndarray,
    dt: float,
    alpha: float = 0.98
):
    """
    Implement complementary filter for attitude estimation.
    
    Combines gyroscope integration (high frequency, drifts over time)
    with star sensor measurements (low frequency, accurate).
    
    Args:
        gyro_data: Gyroscope measurements [n_steps, 3]
        star_data: Star sensor quaternion measurements [n_steps, 4]
        dt: Time step
        alpha: Complementary filter gain (0-1)
        
    Returns:
        Estimated quaternions [n_steps, 4]
    """
    n_steps = len(gyro_data)
    estimated_quaternions = np.zeros((n_steps, 4))
    
    # Initialize with star sensor measurement
    estimated_quaternions[0] = star_data[0]
    
    for i in range(1, n_steps):
        # Get previous estimate
        q_prev = estimated_quaternions[i-1]
        
        # Integrate gyroscope
        omega = gyro_data[i]
        omega_norm = np.linalg.norm(omega)
        
        if omega_norm > 1e-10:
            # Create quaternion from angular velocity
            angle = omega_norm * dt
            axis = omega / omega_norm
            
            # Quaternion from axis-angle
            sin_half = np.sin(angle / 2)
            cos_half = np.cos(angle / 2)
            q_omega = np.array([
                cos_half,
                axis[0] * sin_half,
                axis[1] * sin_half,
                axis[2] * sin_half
            ])
            
            # Propagate estimate
            q_gyro = quaternion_multiply(q_prev, q_omega)
            q_gyro = q_gyro / np.linalg.norm(q_gyro)
        else:
            q_gyro = q_prev
        
        # Get star sensor measurement
        q_star = star_data[i]
        q_star = q_star / np.linalg.norm(q_star)
        
        # Complementary filter: blend gyroscope and star sensor
        # Use SLERP (spherical linear interpolation)
        dot = np.dot(q_gyro, q_star)
        
        if dot < 0:
            q_star = -q_star
            dot = -dot
        
        # Clamp for numerical stability
        dot = np.clip(dot, -1.0, 1.0)
        omega_slerp = np.arccos(dot)
        
        if np.abs(omega_slerp) < 1e-10:
            q_est = q_gyro
        else:
            sin_omega = np.sin(omega_slerp)
            s0 = np.sin((1 - alpha) * omega_slerp) / sin_omega
            s1 = np.sin(alpha * omega_slerp) / sin_omega
            
            q_est = s0 * q_gyro + s1 * q_star
            q_est = q_est / np.linalg.norm(q_est)
        
        estimated_quaternions[i] = q_est
    
    return estimated_quaternions


def quaternion_multiply(q1, q2):
    """Multiply two quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])


def quaternion_to_euler(q):
    """Convert quaternion to Euler angles (roll, pitch, yaw)."""
    w, x, y, z = q
    
    # Roll
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    
    # Pitch
    sinp = 2 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = np.copysign(np.pi / 2, sinp)
    else:
        pitch = np.arcsin(sinp)
    
    # Yaw
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    
    return np.array([roll, pitch, yaw])


def simulate_sensors_and_estimate(data: dict, sensors: dict, dt: float):
    """
    Simulate sensors and perform attitude estimation.
    
    Args:
        data: Simulation data (ground truth)
        sensors: Dictionary of sensors
        dt: Time step
        
    Returns:
        Dictionary with measurements and estimates
    """
    n_steps = len(data['times'])
    
    # Initialize measurement arrays
    gyro_measurements = np.zeros((n_steps, 3))
    star_measurements = np.zeros((n_steps, 4))
    accel_measurements = np.zeros((n_steps, 3))
    
    # Simulate measurements
    for i, t in enumerate(data['times']):
        quat = data['quaternions'][i]
        omega = data['angular_velocities'][i]
        
        # Gyroscope
        gyro_measurements[i] = sensors['gyro'].measure(omega, quat)
        
        # Star sensor (simulate lower sample rate)
        if i % 5 == 0:  # Every 5 steps
            star_measurements[i] = sensors['star_sensor'].measure(quat)
        else:
            star_measurements[i] = star_measurements[max(0, i-1)]  # Hold last measurement
        
        # Accelerometer
        accel_measurements[i] = sensors['accelerometer'].measure(
            np.zeros(3), quat, gravity=np.zeros(3)
        )
    
    # Attitude estimation
    estimated_quaternions = complementary_filter_attitude_estimation(
        gyro_measurements,
        star_measurements,
        dt,
        alpha=0.95
    )
    
    return {
        'gyro': gyro_measurements,
        'star': star_measurements,
        'accel': accel_measurements,
        'estimated': estimated_quaternions
    }


def plot_attitude_estimation_results(
    data: dict,
    measurements: dict
):
    """
    Plot attitude estimation results.
    
    Args:
        data: Ground truth data
        measurements: Measurements and estimates
    """
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle('Attitude Estimation Results', fontsize=16)
    
    times = data['times']
    
    # Convert to Euler angles for comparison
    true_euler = np.array([quaternion_to_euler(q) for q in data['quaternions']])
    estimated_euler = np.array([quaternion_to_euler(q) for q in measurements['estimated']])
    
    # Roll angle
    ax = axes[0, 0]
    ax.plot(times, np.degrees(true_euler[:, 0]), label='True', alpha=0.7)
    ax.plot(times, np.degrees(estimated_euler[:, 0]), label='Estimated', 
           linestyle='--', alpha=0.7)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Roll (deg)')
    ax.set_title('Roll Angle')
    ax.legend()
    ax.grid(True)
    
    # Pitch angle
    ax = axes[0, 1]
    ax.plot(times, np.degrees(true_euler[:, 1]), label='True', alpha=0.7)
    ax.plot(times, np.degrees(estimated_euler[:, 1]), label='Estimated', 
           linestyle='--', alpha=0.7)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Pitch (deg)')
    ax.set_title('Pitch Angle')
    ax.legend()
    ax.grid(True)
    
    # Yaw angle
    ax = axes[1, 0]
    ax.plot(times, np.degrees(true_euler[:, 2]), label='True', alpha=0.7)
    ax.plot(times, np.degrees(estimated_euler[:, 2]), label='Estimated', 
           linestyle='--', alpha=0.7)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Yaw (deg)')
    ax.set_title('Yaw Angle')
    ax.legend()
    ax.grid(True)
    
    # Angular velocity (gyroscope)
    ax = axes[1, 1]
    ax.plot(times, data['angular_velocities'][:, 0], label='True X', alpha=0.7)
    ax.plot(times, measurements['gyro'][:, 0], label='Measured X', 
           linestyle='--', alpha=0.7)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Angular Velocity X (rad/s)')
    ax.set_title('Angular Velocity - X Axis')
    ax.legend()
    ax.grid(True)
    
    # Estimation error
    ax = axes[2, 0]
    error = np.linalg.norm(
        data['quaternions'] - measurements['estimated'], axis=1
    )
    ax.plot(times, error)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Quaternion Error')
    ax.set_title('Attitude Estimation Error')
    ax.grid(True)
    
    # Error statistics
    ax = axes[2, 1]
    ax.text(0.1, 0.8, 'Error Statistics:', transform=ax.transAxes, fontsize=12, fontweight='bold')
    
    euler_error = np.degrees(true_euler - estimated_euler)
    stats_text = f"""
Roll RMS: {np.sqrt(np.mean(euler_error[:, 0]**2)):.2f}°
Pitch RMS: {np.sqrt(np.mean(euler_error[:, 1]**2)):.2f}°
Yaw RMS: {np.sqrt(np.mean(euler_error[:, 2]**2)):.2f}°

Roll Max: {np.max(np.abs(euler_error[:, 0])):.2f}°
Pitch Max: {np.max(np.abs(euler_error[:, 1])):.2f}°
Yaw Max: {np.max(np.abs(euler_error[:, 2])):.2f}°
    """
    ax.text(0.1, 0.5, stats_text, transform=ax.transAxes, fontsize=10, family='monospace')
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('/home/toby/Code/PySpaceDyn/examples/example_10_attitude_estimation.png', 
                dpi=150)
    plt.close()
    print("    Plot saved to: examples/example_10_attitude_estimation.png")


def main():
    """Main simulation loop."""
    
    print("=" * 60)
    print("Example 10: Attitude Estimation with Sensors")
    print("=" * 60)
    
    # Create model
    print("\n[1] Creating spacecraft model...")
    lp = create_spacecraft_model()
    print(f"    Base mass: {lp.base_params.mass} kg")
    
    # Simulate dynamics
    print("\n[2] Simulating attitude dynamics...")
    duration = 60.0  # seconds
    dt = 0.1  # time step
    
    data = simulate_attitude_dynamics(lp, duration, dt)
    print(f"    Duration: {duration} s")
    print(f"    Time steps: {len(data['times'])}")
    
    # Create sensors
    print("\n[3] Creating sensors...")
    sensors = {}
    
    # Gyroscope with realistic noise
    sensors['gyro'] = Gyroscope(
        name='gyro',
        noise_std=0.005,  # rad/s
        bias=np.array([0.001, -0.002, 0.0005])  # rad/s
    )
    print(f"    Gyroscope: noise_std={sensors['gyro'].noise_std} rad/s")
    
    # Star sensor
    sensors['star_sensor'] = StarSensor(
        name='star_sensor',
        noise_std=0.001,  # rad
        field_of_view=60.0,
        num_stars=10
    )
    print(f"    Star sensor: noise_std={sensors['star_sensor'].noise_std} rad")
    
    # Accelerometer
    sensors['accelerometer'] = Accelerometer(
        name='accelerometer',
        noise_std=0.01,  # m/s²
        bias=np.array([0.005, -0.003, 0.002])  # m/s²
    )
    print(f"    Accelerometer: noise_std={sensors['accelerometer'].noise_std} m/s²")
    
    # Simulate sensors and estimate attitude
    print("\n[4] Simulating sensors and estimating attitude...")
    measurements = simulate_sensors_and_estimate(data, sensors, dt)
    print(f"    Gyro measurements: {measurements['gyro'].shape}")
    print(f"    Star measurements: {measurements['star'].shape}")
    print(f"    Estimated attitudes: {measurements['estimated'].shape}")
    
    # Visualize results
    print("\n[5] Creating plots...")
    plot_attitude_estimation_results(data, measurements)
    
    # Compute error statistics
    print("\n[6] Estimation error statistics:")
    
    euler_error = np.degrees(
        np.array([quaternion_to_euler(q) for q in data['quaternions']]) -
        np.array([quaternion_to_euler(q) for q in measurements['estimated']])
    )
    
    print(f"    Roll RMS error: {np.sqrt(np.mean(euler_error[:, 0]**2)):.4f}°")
    print(f"    Pitch RMS error: {np.sqrt(np.mean(euler_error[:, 1]**2)):.4f}°")
    print(f"    Yaw RMS error: {np.sqrt(np.mean(euler_error[:, 2]**2)):.4f}°")
    print(f"    Overall RMS error: {np.sqrt(np.mean(euler_error**2)):.4f}°")
    
    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
