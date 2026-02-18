"""
Example 28: Complete Spacecraft Mission Simulation

Demonstrates a complete spacecraft mission with solar deployment, 
manipulator operation, and sun tracking all together.
"""

import numpy as np
import matplotlib.pyplot as plt
from spacedyn.models import (
    SolarWingConfig,
    ManipulatorConfig,
    create_space_robot_with_solar_wings
)
from spacedyn.orbital import OrbitalElements, OrbitalDynamics
from spacedyn.control import (
    SolarDeploymentController,
    SunTrackingController,
    CoupledDynamicsController
)
from spacedyn.mujoco import (
    OrbitalRobotSimulator,
    SolarArrayVisualization
)


def example_complete_mission():
    """Example: Complete spacecraft mission simulation"""
    
    print("=" * 60)
    print("Example 28: Complete Spacecraft Mission")
    print("=" * 60)
    
    # Mission configuration
    print(f"\nMission Overview:")
    print(f"  Phase 1: Orbit insertion and attitude capture (0-60s)")
    print(f"  Phase 2: Solar array deployment (60-120s)")
    print(f"  Phase 3: Sun tracking activation (120-300s)")
    print(f"  Phase 4: Manipulator operation (300-420s)")
    print(f"  Phase 5: Return to safe mode (420-600s)")
    
    # Create spacecraft
    left_wing = SolarWingConfig(
        position=np.array([-1.5, 0, 0]),
        axis="left",
        num_panels=2,
        panel_length=5.0,
        panel_width=2.0,
        efficiency=0.28,
        deployment_angle=0.0,
        max_deployment_angle=np.pi,
        deployment_speed=0.05
    )
    
    right_wing = SolarWingConfig(
        position=np.array([1.5, 0, 0]),
        axis="right",
        num_panels=2,
        panel_length=5.0,
        panel_width=2.0,
        efficiency=0.28,
        deployment_angle=0.0,
        max_deployment_angle=np.pi,
        deployment_speed=0.05
    )
    
    manipulator = ManipulatorConfig(
        num_joints=7,
        link_lengths=[0.5, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1],
        link_masses=[5.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.5],
        joint_types=['R'] * 7
    )
    
    spacecraft = create_space_robot_with_solar_wings(
        body_mass=150.0,
        body_size=[1.5, 1.0, 1.0],
        left_wing=left_wing,
        right_wing=right_wing,
        manipulator=manipulator
    )
    
    print(f"\nSpacecraft Specifications:")
    print(f"  Total mass: {spacecraft.total_mass:.1f} kg")
    print(f"  Solar area: {2 * 2 * 5.0 * 2.0:.1f} m²")
    print(f"  Max power: {2 * 2 * 5.0 * 2.0 * 1361 * 0.28 / 1000:.1f} kW")
    print(f"  Manipulator DOF: {manipulator.num_joints}")
    
    # Initialize orbit (LEO, 500 km altitude)
    orbital_dynamics = OrbitalDynamics()
    altitude = 500e3  # 500 km
    r0 = altitude + OrbitalDynamics.R_EARTH
    v0 = np.sqrt(OrbitalDynamics.MU / r0)
    
    orbital_state = np.array([r0, 0, 0, 0, v0, 0])
    
    # Initialize controllers
    deployment_ctrl = SolarDeploymentController(
        wing_configs=[left_wing, right_wing],
        deployment_speed=0.05,
        max_torque=50.0
    )
    
    sun_tracker = SunTrackingController(
        max_tracking_rate=np.deg2rad(2.0),
        power_weight=1.0
    )
    
    coupled_ctrl = CoupledDynamicsController()
    
    # Simulation parameters
    dt = 0.1
    duration = 600  # 10 minutes
    time = np.arange(0, duration, dt)
    num_steps = len(time)
    
    print(f"\nSimulation Parameters:")
    print(f"  Duration: {duration} s")
    print(f"  Time step: {dt} s")
    print(f"  Steps: {num_steps}")
    
    # Storage arrays
    left_wing_angle = np.zeros(num_steps)
    right_wing_angle = np.zeros(num_steps)
    power = np.zeros(num_steps)
    orbital_pos = np.zeros((num_steps, 3))
    attitude_q = np.zeros((num_steps, 4))
    attitude_euler = np.zeros((num_steps, 3))
    manipulator_q = np.zeros((num_steps, manipulator.num_joints))
    phase_indicator = np.zeros(num_steps)
    
    # Sun direction (simplified)
    sun_vector = np.array([1.0, 0, 0.3])
    sun_vector = sun_vector / np.linalg.norm(sun_vector)
    
    # Mission phases
    phases = {
        1: (0, 60),
        2: (60, 120),
        3: (120, 300),
        4: (300, 420),
        5: (420, 600)
    }
    
    print(f"\nStarting mission simulation...")
    
    # Main simulation loop
    for i, t in enumerate(time):
        # Determine current phase
        current_phase = 1
        for phase_id, (start, end) in phases.items():
            if start <= t < end:
                current_phase = phase_id
                break
        phase_indicator[i] = current_phase
        
        # Propagate orbit
        orbital_state = orbital_dynamics.propagate(orbital_state, dt)
        orbital_pos[i, :] = orbital_state[:3]
        
        # Update attitude (simplified)
        r_norm = orbital_state[:3] / np.linalg.norm(orbital_state[:3])
        attitude_q[i, :] = np.array([1.0, 0, 0, 0])  # Simple attitude
        
        # Solar deployment (Phase 2)
        if current_phase == 2 and i == int(phases[2][0] / dt):
            deployment_ctrl.start_deployment_sequence()
        
        # Wing angles
        if current_phase >= 2:
            left_wing_angle[i] = min(left_wing.max_deployment_angle,
                                     left_wing_angle[max(0, i-1)] + 
                                     left_wing.deployment_speed * dt)
            right_wing_angle[i] = min(right_wing.max_deployment_angle,
                                      right_wing_angle[max(0, i-1)] + 
                                      right_wing.deployment_speed * dt)
        
        # Sun tracking (Phase 3+)
        wing_angles_dict = {'left': left_wing_angle[i], 'right': right_wing_angle[i]}
        if current_phase >= 3:
            optimal_angles = sun_tracker.compute_tracking_angles(sun_vector)
            wing_angles_dict = optimal_angles
            left_wing_angle[i] = optimal_angles['left']
            right_wing_angle[i] = optimal_angles['right']
        
        # Compute power
        left_power = left_wing.get_power_output(sun_vector, np.eye(3), wing_angles_dict['left'])
        right_power = right_wing.get_power_output(sun_vector, np.eye(3), wing_angles_dict['right'])
        power[i] = left_power + right_power
        
        # Manipulator operation (Phase 4)
        if current_phase == 4:
            progress = (t - phases[4][0]) / (phases[4][1] - phases[4][0])
            if progress < 0.5:
                # Extend
                p = progress * 2
                manipulator_q[i, 0] = p * np.pi/4
                manipulator_q[i, 1] = p * np.pi/6
                manipulator_q[i, 2] = p * np.pi/3
            else:
                # Retract
                p = (progress - 0.5) * 2
                base_q = manipulator_q[int(phases[4][0] / dt) + int((phases[4][1] - phases[4][0]) / dt / 2 / dt)]
                manipulator_q[i, :] = base_q * (1 - p)
        
        # Update sun tracker
        sun_tracker.update_power(power[i])
    
    # Compute statistics
    total_energy = np.sum(power) * dt / 3600  # Wh
    avg_power = np.mean(power)
    max_power = np.max(power)
    
    print(f"\nMission Results:")
    print(f"  Total energy generated: {total_energy:.2f} Wh")
    print(f"  Average power: {avg_power/1000:.2f} kW")
    print(f"  Peak power: {max_power/1000:.2f} kW")
    print(f"  Final left wing angle: {np.degrees(left_wing_angle[-1]):.1f} deg")
    print(f"  Final right wing angle: {np.degrees(right_wing_angle[-1]):.1f} deg")
    
    # Phase statistics
    print(f"\nPhase Statistics:")
    for phase_id, (start, end) in phases.items():
        phase_mask = (time >= start) & (time < end)
        phase_power = power[phase_mask]
        print(f"  Phase {phase_id} ({start}-{end}s):")
        print(f"    Avg power: {np.mean(phase_power)/1000:.2f} kW")
        print(f"    Energy: {np.sum(phase_power) * dt / 3600:.2f} Wh")
    
    # Create visualizations
    viz = SolarArrayVisualization()
    
    # Mission timeline
    phase_list = []
    for phase_id, (start, end) in phases.items():
        phase_list.append({
            'name': f'Phase {phase_id}',
            'start_time': start,
            'duration': end - start
        })
    
    viz.plot_mission_timeline(phase_list, save_path='example_28_mission_timeline.png')
    
    # Deployment and tracking
    wing_data = {
        'left_wing': left_wing_angle,
        'right_wing': right_wing_angle
    }
    
    viz.plot_deployment_sequence(
        time,
        wing_data,
        power=power,
        save_path='example_28_deployment_tracking.png'
    )
    
    # Power generation
    viz.plot_power_generation(
        time,
        power,
        target_power=15000,  # 15 kW target
        save_path='example_28_power_mission.png'
    )
    
    # Phase power breakdown
    fig, ax = plt.subplots(figsize=(12, 6))
    
    phase_colors = viz.colors[:5]
    phase_labels = [f'Phase {i}' for i in range(1, 6)]
    
    bottom = np.zeros(len(time))
    for i, (phase_id, (start, end)) in enumerate(phases.items()):
        phase_mask = (time >= start) & (time < end)
        phase_power = np.where(phase_mask, power, 0)
        ax.fill_between(time, bottom, bottom + phase_power,
                       color=phase_colors[i], alpha=0.7, label=phase_labels[i])
        bottom += phase_power
    
    ax.set_xlabel('Time [s]', fontsize=11)
    ax.set_ylabel('Power [W]', fontsize=11)
    ax.set_title('Mission Power Generation by Phase', fontsize=12, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('example_28_phase_power.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Orbital altitude
    altitude = np.linalg.norm(orbital_pos, axis=1) - OrbitalDynamics.R_EARTH
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(time / 60, altitude / 1000, 'b-', linewidth=2)
    ax.set_xlabel('Time [min]', fontsize=11)
    ax.set_ylabel('Altitude [km]', fontsize=11)
    ax.set_title('Orbital Altitude', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('example_28_orbital_altitude.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Manipulator joint angles
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    axes = axes.flatten()
    
    for j in range(manipulator.num_joints):
        axes[j].plot(time / 60, np.degrees(manipulator_q[:, j]), 'b-', linewidth=1.5)
        axes[j].axvspan(phases[4][0]/60, phases[4][1]/60, alpha=0.2, color='red', label='Operation')
        axes[j].set_xlabel('Time [min]', fontsize=10)
        axes[j].set_ylabel('Angle [deg]', fontsize=10)
        axes[j].set_title(f'Joint {j+1}', fontsize=11, fontweight='bold')
        axes[j].grid(True, alpha=0.3)
        if j == 0:
            axes[j].legend(loc='best', fontsize=9)
    
    plt.suptitle('Manipulator Joint Angles During Mission', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('example_28_manipulator_angles.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Summary dashboard
    viz.create_summary_dashboard(
        time,
        wing_data,
        power,
        save_path='example_28_mission_dashboard.png'
    )
    
    print(f"\nGenerated visualizations:")
    print(f"  - example_28_mission_timeline.png")
    print(f"  - example_28_deployment_tracking.png")
    print(f"  - example_28_power_mission.png")
    print(f"  - example_28_phase_power.png")
    print(f"  - example_28_orbital_altitude.png")
    print(f"  - example_28_manipulator_angles.png")
    print(f"  - example_28_mission_dashboard.png")
    
    print(f"\n{'='*60}")
    print(f"Mission Simulation Complete!")
    print(f"{'='*60}")


if __name__ == '__main__':
    example_complete_mission()
