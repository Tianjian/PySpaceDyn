"""
Example 26: Solar Power Tracking and Sun Tracking Control

Demonstrates sun tracking control for maximum power generation.
Shows automatic sun tracking algorithms and power optimization.
"""

import numpy as np
import matplotlib.pyplot as plt
from spacedyn.models import (
    SolarWingConfig,
    create_simple_solar_satellite
)
from spacedyn.orbital import OrbitalElements, OrbitalDynamics
from spacedyn.control import SunTrackingController
from spacedyn.mujoco import SolarArrayVisualization


def example_sun_tracking():
    """Example: Sun tracking for maximum power generation"""
    
    print("=" * 60)
    print("Example 26: Solar Power Tracking")
    print("=" * 60)
    
    # Create solar wing configurations
    left_wing = SolarWingConfig(
        position=np.array([-1.0, 0, 0]),
        axis="left",
        num_panels=2,
        panel_length=5.0,
        panel_width=2.0,
        efficiency=0.28,
        deployment_angle=np.pi  # Fully deployed
    )
    
    right_wing = SolarWingConfig(
        position=np.array([1.0, 0, 0]),
        axis="right",
        num_panels=2,
        panel_length=5.0,
        panel_width=2.0,
        efficiency=0.28,
        deployment_angle=np.pi  # Fully deployed
    )
    
    # Create satellite
    sat = create_simple_solar_satellite(
        body_mass=100.0,
        left_wing=left_wing,
        right_wing=right_wing
    )
    
    print(f"\nSatellite Configuration:")
    print(f"  Total mass: {sat.total_mass:.1f} kg")
    print(f"  Solar area: {2 * 2 * 5.0 * 2.0:.1f} m²")
    print(f"  Peak power: {2 * 2 * 5.0 * 2.0 * 1361 * 0.28 / 1000:.1f} kW")
    
    # Create sun tracking controller
    sun_tracker = SunTrackingController(
        max_tracking_rate=np.deg2rad(2.0),  # 2 deg/s
        power_weight=1.0,
        torque_weight=0.1
    )
    
    print(f"\nSun Tracking Controller:")
    print(f"  Max tracking rate: {np.rad2deg(sun_tracker.max_tracking_rate):.1f} deg/s")
    print(f"  Tracking enabled: {sun_tracker.enabled}")
    
    # Simulate orbit with varying sun angle
    print(f"\nSimulating orbit power generation...")
    
    # LEO orbit (90 min period)
    orbital_dynamics = OrbitalDynamics()
    r_ecef = 7000e3  # 7000 km radius
    
    # Initialize orbital state (circular, equatorial)
    r0 = np.array([r_ecef, 0, 0])
    v0 = np.array([0, np.sqrt(OrbitalDynamics.MU / r_ecef), 0])
    orbital_state = np.concatenate([r0, v0])
    
    # Simulate one orbit
    dt = 10  # 10 second steps
    orbit_period = 90 * 60  # 90 minutes
    time = np.arange(0, orbit_period, dt)
    
    # Sun direction (simplified: fixed in ECI)
    sun_vector = np.array([1.0, 0.3, 0.2])
    sun_vector = sun_vector / np.linalg.norm(sun_vector)
    
    # Storage arrays
    power_static = np.zeros(len(time))  # Fixed wings
    power_tracked = np.zeros(len(time))  # Sun tracking
    power_optimized = np.zeros(len(time))  # Power optimization
    wing_angles = {
        'left': np.zeros(len(time)),
        'right': np.zeros(len(time))
    }
    sun_angles_deg = np.zeros(len(time))
    power_history = np.zeros(len(time))
    
    # Initial wing angles (perpendicular to body)
    wing_angles['left'][:] = np.pi
    wing_angles['right'][:] = np.pi
    
    # Sun tracking
    for i, t in enumerate(time):
        # Propagate orbit
        orbital_state = orbital_dynamics.propagate(orbital_state, dt)
        r_body = orbital_state[:3]
        
        # Compute sun angle in body frame
        # Simplified: assume body is nadir-pointing
        r_body_norm = r_body / np.linalg.norm(r_body)
        
        # Sun vector in body frame (ECI to body rotation simplified)
        sun_body = sun_vector - 2 * np.dot(sun_vector, r_body_norm) * r_body_norm
        sun_body = sun_body / np.linalg.norm(sun_body)
        
        # Sun incidence angle
        sun_angles_deg[i] = np.degrees(np.arccos(np.abs(sun_body[0])))
        
        # Power without tracking (fixed wings perpendicular to body)
        left_power = left_wing.get_power_output(sun_vector, np.eye(3), wing_angles['left'][i])
        right_power = right_wing.get_power_output(sun_vector, np.eye(3), wing_angles['right'][i])
        power_static[i] = left_power + right_power
        
        # Compute optimal tracking angles
        optimal_angles = sun_tracker.compute_tracking_angles(sun_vector)
        
        # Power with tracking
        left_power = left_wing.get_power_output(sun_vector, np.eye(3), optimal_angles['left'])
        right_power = right_wing.get_power_output(sun_vector, np.eye(3), optimal_angles['right'])
        power_tracked[i] = left_power + right_power
        
        wing_angles['left'][i] = optimal_angles['left']
        wing_angles['right'][i] = optimal_angles['right']
        
        # Update tracker
        sun_tracker.update_power(power_tracked[i])
    
    # Power optimization mode
    print(f"\nSimulating power optimization mode...")
    sun_tracker.power_optimization_mode = True
    
    for i, t in enumerate(time):
        optimal_angles = sun_tracker.compute_tracking_angles(sun_vector)
        
        left_power = left_wing.get_power_output(sun_vector, np.eye(3), optimal_angles['left'])
        right_power = right_wing.get_power_output(sun_vector, np.eye(3), optimal_angles['right'])
        power_optimized[i] = left_power + right_power
    
    # Statistics
    avg_power_static = np.mean(power_static)
    avg_power_tracked = np.mean(power_tracked)
    avg_power_optimized = np.mean(power_optimized)
    
    energy_static = np.sum(power_static) * dt / 3600  # Wh
    energy_tracked = np.sum(power_tracked) * dt / 3600
    energy_optimized = np.sum(power_optimized) * dt / 3600
    
    print(f"\nPower Generation Statistics:")
    print(f"  Fixed wings:")
    print(f"    Avg power: {avg_power_static/1000:.2f} kW")
    print(f"    Total energy: {energy_static:.2f} Wh")
    print(f"  Sun tracking:")
    print(f"    Avg power: {avg_power_tracked/1000:.2f} kW")
    print(f"    Total energy: {energy_tracked:.2f} Wh")
    print(f"    Improvement: {(avg_power_tracked/avg_power_static - 1)*100:.1f}%")
    print(f"  Power optimization:")
    print(f"    Avg power: {avg_power_optimized/1000:.2f} kW")
    print(f"    Total energy: {energy_optimized:.2f} Wh")
    print(f"    Improvement: {(avg_power_optimized/avg_power_static - 1)*100:.1f}%")
    
    # Create visualizations
    viz = SolarArrayVisualization()
    
    # Power comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(time / 60, power_static / 1000, 'r--', linewidth=1.5, label='Fixed wings')
    ax.plot(time / 60, power_tracked / 1000, 'b-', linewidth=2, label='Sun tracking')
    ax.plot(time / 60, power_optimized / 1000, 'g-', linewidth=2, label='Power optimization')
    ax.set_xlabel('Time [min]', fontsize=11)
    ax.set_ylabel('Power [kW]', fontsize=11)
    ax.set_title('Power Generation Comparison', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    plt.tight_layout()
    plt.savefig('example_26_power_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Wing angles
    viz.plot_deployment_sequence(
        time,
        wing_angles,
        save_path='example_26_tracking_angles.png'
    )
    
    # Sun angle and power correlation
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    ax1.set_xlabel('Time [min]', fontsize=11)
    ax1.set_ylabel('Sun Angle [deg]', fontsize=11, color='blue')
    ax1.plot(time / 60, sun_angles_deg, 'b-', linewidth=1.5, label='Sun angle')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1.grid(True, alpha=0.3)
    
    ax2 = ax1.twinx()
    ax2.set_ylabel('Power [kW]', fontsize=11, color='green')
    ax2.plot(time / 60, power_tracked / 1000, 'g-', linewidth=2, label='Power (tracked)')
    ax2.tick_params(axis='y', labelcolor='green')
    
    ax1.set_title('Sun Angle vs Power Generation', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig('example_26_sun_angle_power.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Power vs sun angle scatter
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(sun_angles_deg, power_tracked / 1000, alpha=0.5, s=10)
    ax.set_xlabel('Sun Incidence Angle [deg]', fontsize=11)
    ax.set_ylabel('Power [kW]', fontsize=11)
    ax.set_title('Power vs Sun Incidence Angle', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('example_26_power_sun_angle.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Cumulative energy
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(time / 60, energy_static / 1000, 'r--', linewidth=1.5, label='Fixed')
    ax.plot(time / 60, energy_tracked / 1000, 'b-', linewidth=2, label='Sun tracking')
    ax.plot(time / 60, energy_optimized / 1000, 'g-', linewidth=2, label='Optimization')
    ax.set_xlabel('Time [min]', fontsize=11)
    ax.set_ylabel('Cumulative Energy [kWh]', fontsize=11)
    ax.set_title('Cumulative Energy Generation', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    plt.tight_layout()
    plt.savefig('example_26_cumulative_energy.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nGenerated visualizations:")
    print(f"  - example_26_power_comparison.png")
    print(f"  - example_26_tracking_angles.png")
    print(f"  - example_26_sun_angle_power.png")
    print(f"  - example_26_power_sun_angle.png")
    print(f"  - example_26_cumulative_energy.png")


def example_attitude_sweep():
    """Example: Power vs attitude sweep"""
    
    print("\n" + "=" * 60)
    print("Attitude Sweep Demo")
    print("=" * 60)
    
    # Create single solar wing
    wing = SolarWingConfig(
        position=np.array([1.0, 0, 0]),
        axis="right",
        num_panels=2,
        panel_length=5.0,
        panel_width=2.0,
        efficiency=0.28,
        deployment_angle=np.pi
    )
    
    # Sun direction
    sun_vector = np.array([1.0, 0, 0])
    
    # Attitude sweep
    yaw_range = np.linspace(-np.pi, np.pi, 50)
    pitch_range = np.linspace(-np.pi/2, np.pi/2, 50)
    roll_range = np.linspace(-np.pi/2, np.pi/2, 50)
    
    print(f"\nPerforming attitude sweep...")
    
    # Yaw sweep
    power_yaw = np.zeros(len(yaw_range))
    for i, yaw in enumerate(yaw_range):
        # Rotation from ECI to body (simplified)
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        power_yaw[i] = wing.get_power_output(sun_vector, R, np.pi)
    
    # Pitch sweep
    power_pitch = np.zeros(len(pitch_range))
    for i, pitch in enumerate(pitch_range):
        c, s = np.cos(pitch), np.sin(pitch)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        power_pitch[i] = wing.get_power_output(sun_vector, R, np.pi)
    
    # Roll sweep
    power_roll = np.zeros(len(roll_range))
    for i, roll in enumerate(roll_range):
        c, s = np.cos(roll), np.sin(roll)
        R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        power_roll[i] = wing.get_power_output(sun_vector, R, np.pi)
    
    # Create visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].plot(np.degrees(yaw_range), power_yaw / 1000, 'b-', linewidth=2)
    axes[0].set_xlabel('Yaw [deg]', fontsize=11)
    axes[0].set_ylabel('Power [kW]', fontsize=11)
    axes[0].set_title('Power vs Yaw', fontsize=11, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(np.degrees(pitch_range), power_pitch / 1000, 'r-', linewidth=2)
    axes[1].set_xlabel('Pitch [deg]', fontsize=11)
    axes[1].set_ylabel('Power [kW]', fontsize=11)
    axes[1].set_title('Power vs Pitch', fontsize=11, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(np.degrees(roll_range), power_roll / 1000, 'g-', linewidth=2)
    axes[2].set_xlabel('Roll [deg]', fontsize=11)
    axes[2].set_ylabel('Power [kW]', fontsize=11)
    axes[2].set_title('Power vs Roll', fontsize=11, fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    
    plt.suptitle('Power vs Attitude Angles', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('example_26_attitude_sweep.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2D power map (yaw-pitch)
    print(f"\nGenerating 2D power map...")
    yaw_grid, pitch_grid = np.meshgrid(yaw_range, pitch_range)
    power_map = np.zeros_like(yaw_grid)
    
    for i in range(yaw_grid.shape[0]):
        for j in range(yaw_grid.shape[1]):
            yaw = yaw_grid[i, j]
            pitch = pitch_grid[i, j]
            
            # Combined rotation
            c1, s1 = np.cos(yaw), np.sin(yaw)
            c2, s2 = np.cos(pitch), np.sin(pitch)
            
            R = np.array([
                [c1*c2, -s1, c1*s2],
                [s1*c2, c1, s1*s2],
                [-s2, 0, c2]
            ])
            
            power_map[i, j] = wing.get_power_output(sun_vector, R, np.pi)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    contour = ax.contourf(np.degrees(yaw_range), np.degrees(pitch_range), 
                        power_map / 1000, levels=20, cmap='viridis')
    cbar = plt.colorbar(contour, ax=ax)
    cbar.set_label('Power [kW]', fontsize=11)
    ax.set_xlabel('Yaw [deg]', fontsize=11)
    ax.set_ylabel('Pitch [deg]', fontsize=11)
    ax.set_title('Power Map: Yaw vs Pitch', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('example_26_power_map.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nGenerated visualizations:")
    print(f"  - example_26_attitude_sweep.png")
    print(f"  - example_26_power_map.png")


if __name__ == '__main__':
    example_sun_tracking()
    example_attitude_sweep()
