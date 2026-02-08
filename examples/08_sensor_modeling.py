"""
Example 08: Sensor Modeling

This example demonstrates sensor modeling for space robots.
It shows how to:
1. Create various sensors (Gyroscope, StarSensor, Accelerometer)
2. Simulate sensor measurements with noise
3. Use sensor data for attitude estimation
4. Visualize sensor measurements

Author: PySpaceDyn Team
Date: 2026
"""

import numpy as np
import matplotlib.pyplot as plt

from spacedyn.models import SpaceDynState, ModelParameters, LinkParameters
from spacedyn.dynamics import Dynamics
from spacedyn.mujoco.sensors import Gyroscope, StarSensor, Accelerometer, Magnetometer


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
    Simulate spacecraft attitude dynamics.
    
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
    sv.base_quaternion = np.array([1.0, 0.0, 0.0, 0.0])
    sv.base_angular_velocity = np.array([0.01, 0.02, 0.005])  # rad/s
    
    # Storage
    times = []
    quaternions = []
    angular_velocities = []
    
    # Simulate
    gravity = np.array([0.0, 0.0, 0.0])  # Space environment
    
    for i in range(n_steps):
        # Store data
        times.append(i * dt)
        quaternions.append(sv.base_quaternion.copy())
        angular_velocities.append(sv.base_angular_velocity.copy())
        
        # Integrate dynamics
        sv = Dynamics.f_dyn_rk(lp, sv, dt, gravity)
    
    return {
        'times': np.array(times),
        'quaternions': np.array(quaternions),
        'angular_velocities': np.array(angular_velocities)
    }


def simulate_sensors(data: dict, sensors: dict):
    """
    Simulate sensor measurements.
    
    Args:
        data: Simulation data
        sensors: Dictionary of sensors
        
    Returns:
        Dictionary with sensor measurements
    """
    measurements = {}
    
    # Initialize measurement arrays
    for name in sensors:
        if name == 'gyro':
            measurements['gyro'] = np.zeros((len(data['times']), 3))
        elif name == 'star_sensor':
            measurements['star_sensor'] = np.zeros((len(data['times']), 4))
            measurements['star_sensor_euler'] = np.zeros((len(data['times']), 3))
        elif name == 'accelerometer':
            measurements['accelerometer'] = np.zeros((len(data['times']), 3))
        elif name == 'magnetometer':
            measurements['magnetometer'] = np.zeros((len(data['times']), 3))
    
    # Simulate measurements
    for i, t in enumerate(data['times']):
        quat = data['quaternions'][i]
        omega = data['angular_velocities'][i]
        
        # Position for magnetometer (assume circular orbit)
        orbit_radius = 7000.0  # km
        orbit_speed = 7.5e-3  # rad/s
        position = np.array([
            orbit_radius * np.cos(orbit_speed * t),
            orbit_radius * np.sin(orbit_speed * t),
            0.0
        ])
        
        # Gyroscope
        if 'gyro' in sensors:
            measurements['gyro'][i] = sensors['gyro'].measure(omega, quat)
        
        # Star sensor
        if 'star_sensor' in sensors:
            measurements['star_sensor'][i] = sensors['star_sensor'].measure(quat)
            measurements['star_sensor_euler'][i] = sensors['star_sensor'].measure_euler(quat)
        
        # Accelerometer (assume zero acceleration except noise)
        if 'accelerometer' in sensors:
            measurements['accelerometer'][i] = sensors['accelerometer'].measure(
                np.zeros(3), quat, gravity=np.zeros(3)
            )
        
        # Magnetometer
        if 'magnetometer' in sensors:
            measurements['magnetometer'][i] = sensors['magnetometer'].measure(position, quat)
    
    return measurements


def plot_sensor_data(data: dict, measurements: dict):
    """
    Plot sensor measurements vs ground truth.
    
    Args:
        data: Ground truth data
        measurements: Sensor measurements
    """
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    fig.suptitle('Sensor Modeling Results', fontsize=16)
    
    times = data['times']
    
    # Gyroscope
    if 'gyro' in measurements:
        for i, axis in enumerate(['x', 'y', 'z']):
            ax = axes[0, i]
            ax.plot(times, data['angular_velocities'][:, i], 
                   label='True', alpha=0.7)
            ax.plot(times, measurements['gyro'][:, i], 
                   label='Measured', linestyle='--', alpha=0.7)
            ax.set_xlabel('Time (s)')
            ax.set_ylabel(f'Angular Velocity {axis} (rad/s)')
            ax.set_title(f'Gyroscope - {axis} Axis')
            ax.legend()
            ax.grid(True)
    
    # Star Sensor (Quaternion)
    if 'star_sensor' in measurements:
        for i, comp in enumerate(['w', 'x', 'y', 'z']):
            ax = axes[1, i] if i < 3 else axes[2, 0]
            ax.plot(times, data['quaternions'][:, i], 
                   label='True', alpha=0.7)
            ax.plot(times, measurements['star_sensor'][:, i], 
                   label='Measured', linestyle='--', alpha=0.7)
            ax.set_xlabel('Time (s)')
            ax.set_ylabel(f'Quaternion {comp}')
            ax.set_title(f'Star Sensor - {comp}')
            ax.legend()
            ax.grid(True)
    
    # Accelerometer
    if 'accelerometer' in measurements:
        ax = axes[2, 1]
        ax.plot(times, measurements['accelerometer'][:, 0], 
               label='X', alpha=0.7)
        ax.plot(times, measurements['accelerometer'][:, 1], 
               label='Y', alpha=0.7)
        ax.plot(times, measurements['accelerometer'][:, 2], 
               label='Z', alpha=0.7)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Acceleration (m/s²)')
        ax.set_title('Accelerometer')
        ax.legend()
        ax.grid(True)
    
    # Magnetometer
    if 'magnetometer' in measurements:
        ax = axes[2, 2]
        ax.plot(times, measurements['magnetometer'][:, 0], 
               label='X', alpha=0.7)
        ax.plot(times, measurements['magnetometer'][:, 1], 
               label='Y', alpha=0.7)
        ax.plot(times, measurements['magnetometer'][:, 2], 
               label='Z', alpha=0.7)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Magnetic Field (µT)')
        ax.set_title('Magnetometer')
        ax.legend()
        ax.grid(True)
    
    plt.tight_layout()
    plt.savefig('/home/toby/Code/PySpaceDyn/examples/example_08_sensor_modeling.png', 
                dpi=150)
    plt.close()
    print("    Plot saved to: examples/example_08_sensor_modeling.png")


def main():
    """Main simulation loop."""
    
    print("=" * 60)
    print("Example 08: Sensor Modeling")
    print("=" * 60)
    
    # Create model
    print("\n[1] Creating spacecraft model...")
    lp = create_spacecraft_model()
    print(f"    Base mass: {lp.base_params.mass} kg")
    print(f"    Base inertia: {lp.base_params.inertia}")
    
    # Simulate dynamics
    print("\n[2] Simulating attitude dynamics...")
    duration = 30.0  # seconds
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
        noise_std=0.01,  # rad/s
        bias=np.array([0.001, -0.002, 0.0005])  # rad/s
    )
    print(f"    Gyroscope: noise_std={sensors['gyro'].noise_std} rad/s")
    print(f"                bias={sensors['gyro'].bias}")
    
    # Star sensor
    sensors['star_sensor'] = StarSensor(
        name='star_sensor',
        noise_std=0.001,  # rad
        field_of_view=60.0,
        num_stars=10
    )
    print(f"    Star sensor: noise_std={sensors['star_sensor'].noise_std} rad")
    print(f"                 FOV={np.degrees(sensors['star_sensor'].field_of_view):.1f}°")
    
    # Accelerometer
    sensors['accelerometer'] = Accelerometer(
        name='accelerometer',
        noise_std=0.01,  # m/s²
        bias=np.array([0.005, -0.003, 0.002])  # m/s²
    )
    print(f"    Accelerometer: noise_std={sensors['accelerometer'].noise_std} m/s²")
    print(f"                   bias={sensors['accelerometer'].bias}")
    
    # Magnetometer
    sensors['magnetometer'] = Magnetometer(
        name='magnetometer',
        noise_std=0.1,  # µT
        magnetic_declination=np.radians(5.0),
        magnetic_inclination=np.radians(60.0)
    )
    print(f"    Magnetometer: noise_std={sensors['magnetometer'].noise_std} µT")
    
    # Simulate sensor measurements
    print("\n[4] Simulating sensor measurements...")
    measurements = simulate_sensors(data, sensors)
    print(f"    Gyroscope: {measurements['gyro'].shape}")
    print(f"    Star sensor: {measurements['star_sensor'].shape}")
    print(f"    Accelerometer: {measurements['accelerometer'].shape}")
    print(f"    Magnetometer: {measurements['magnetometer'].shape}")
    
    # Visualize results
    print("\n[5] Creating plots...")
    plot_sensor_data(data, measurements)
    
    # Print statistics
    print("\n[6] Measurement statistics:")
    
    # Gyroscope error statistics
    gyro_error = measurements['gyro'] - data['angular_velocities']
    print(f"    Gyroscope RMS error: {np.sqrt(np.mean(gyro_error**2)):.4f} rad/s")
    print(f"    Gyroscope max error: {np.max(np.abs(gyro_error)):.4f} rad/s")
    
    # Star sensor error statistics
    star_error = measurements['star_sensor'] - data['quaternions']
    print(f"    Star sensor RMS error: {np.sqrt(np.mean(star_error**2)):.4f}")
    print(f"    Star sensor max error: {np.max(np.abs(star_error)):.4f}")
    
    # Accelerometer statistics (should be near zero)
    accel_rms = np.sqrt(np.mean(measurements['accelerometer']**2))
    print(f"    Accelerometer RMS: {accel_rms:.4f} m/s²")
    
    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
