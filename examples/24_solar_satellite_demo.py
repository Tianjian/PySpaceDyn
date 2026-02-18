"""
Example 24: Solar Array Satellite Demonstration

Demonstrates the solar array satellite model features:
1. Create satellite with deployable solar wings
2. Create space robot with solar wings and manipulator arm
3. Compute power generation for different configurations
4. Analyze system mass and center of mass

Author: PySpaceDyn Team
Date: 2026
"""

import numpy as np
import matplotlib.pyplot as plt

from spacedyn.models import (
    create_simple_solar_satellite,
    create_space_robot_with_solar_wings,
    SolarWingConfig,
    ManipulatorConfig,
    SolarArraySatellite,
    LinkParameters
)
from spacedyn.orbital.attitude_dynamics import AttitudeDynamics


def demo_simple_satellite():
    """Demonstrate simple satellite with solar wings."""
    print("=" * 60)
    print("Demo 1: Simple Satellite with Solar Wings")
    print("=" * 60)
    
    # Create satellite with both wings
    sat = create_simple_solar_satellite(
        body_mass=100.0,
        has_left_wing=True,
        has_right_wing=True
    )
    
    print(f"\n[1] Satellite Configuration:")
    print(f"    Body mass: {sat.body_params.mass} kg")
    print(f"    Total mass: {sat.total_mass:.1f} kg")
    print(f"    Left wing: {'Yes' if sat.left_wing else 'No'}")
    print(f"    Right wing: {'Yes' if sat.right_wing else 'No'}")
    
    if sat.left_wing:
        print(f"    Left wing mass: {sat.left_wing.get_total_mass():.1f} kg")
        print(f"    Left wing area: {sat.left_wing.panel_length * sat.left_wing.panel_width * sat.left_wing.num_panels:.1f} m²")
    
    if sat.right_wing:
        print(f"    Right wing mass: {sat.right_wing.get_total_mass():.1f} kg")
        print(f"    Right wing area: {sat.right_wing.panel_length * sat.right_wing.panel_width * sat.right_wing.num_panels:.1f} m²")


def demo_space_robot():
    """Demonstrate space robot with solar wings and arm."""
    print("\n" + "=" * 60)
    print("Demo 2: Space Robot with Solar Wings and Manipulator")
    print("=" * 60)
    
    # Create space robot
    robot = create_space_robot_with_solar_wings(
        body_mass=100.0,
        arm_dof=7,
        has_solar_wings=True
    )
    
    print(f"\n[2] Space Robot Configuration:")
    print(f"    Body mass: {robot.body_params.mass} kg")
    print(f"    Total mass: {robot.total_mass:.1f} kg")
    
    if robot.manipulator:
        print(f"    Manipulator DOF: {robot.manipulator.num_joints}")
        print(f"    Manipulator mass: {robot.manipulator.get_total_mass():.1f} kg")
        print(f"    Gripper type: {robot.manipulator.gripper_type}")
    
    if robot.left_wing and robot.right_wing:
        total_wing_mass = robot.left_wing.get_total_mass() + robot.right_wing.get_total_mass()
        print(f"    Total wing mass: {total_wing_mass:.1f} kg")


def demo_power_generation():
    """Demonstrate power generation analysis."""
    print("\n" + "=" * 60)
    print("Demo 3: Power Generation Analysis")
    print("=" * 60)
    
    # Create satellite
    sat = create_simple_solar_satellite(
        body_mass=100.0,
        has_left_wing=True,
        has_right_wing=True
    )
    
    # Sun direction (in ECI frame)
    sun_vector = np.array([1.0, 0, 0])
    
    # Test different deployment angles
    angles = np.linspace(0, np.pi, 19)  # 0 to 180 degrees
    power_single_wing = []
    power_both_wings = []
    
    print(f"\n[3] Power Generation vs Deployment Angle:")
    print(f"    Sun direction: [{sun_vector[0]}, {sun_vector[1]}, {sun_vector[2]}]")
    print(f"    Total area per wing: {sat.left_wing.panel_length * sat.left_wing.panel_width * sat.left_wing.num_panels:.1f} m²")
    
    for angle in angles:
        # Single right wing
        power_right = sat.right_wing.get_power_output(
            sun_vector, np.eye(3), angle
        )
        power_single_wing.append(power_right / 1000.0)  # kW
        
        # Both wings
        wing_angles = {'left': angle, 'right': angle}
        power_total = sat.compute_power_generation(
            sun_vector, np.array([1.0, 0, 0, 0]), wing_angles
        )
        power_both_wings.append(power_total / 1000.0)  # kW
        
        print(f"    {np.degrees(angle):6.1f}°:  {power_right/1000:6.2f} kW (single)  {power_total/1000:6.2f} kW (both)")
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(np.degrees(angles), power_single_wing, label='Single Wing', linewidth=2)
    ax.plot(np.degrees(angles), power_both_wings, label='Both Wings', linewidth=2)
    ax.set_xlabel('Deployment Angle [deg]', fontsize=12)
    ax.set_ylabel('Power Generation [kW]', fontsize=12)
    ax.set_title('Solar Array Power Generation', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=12)
    ax.set_xlim(0, 180)
    
    # Add annotations
    max_angle = angles[np.argmax(power_both_wings)]
    max_power = max(power_both_wings)
    ax.annotate(f'Max: {max_power:.1f} kW at {np.degrees(max_angle):.0f}°',
               xy=(np.degrees(max_angle), max_power),
               xytext=(np.degrees(max_angle)+20, max_power-2),
               fontsize=11,
               arrowprops=dict(arrowstyle='->', lw=1.5))
    
    plt.tight_layout()
    plt.savefig('/home/toby/Code/PySpaceDyn/examples/example_24_solar_power.png', dpi=150)
    print(f"\n    Plot saved to: examples/example_24_solar_power.png")
    plt.close()


def demo_attitude_dependence():
    """Demonstrate power vs attitude angle."""
    print("\n" + "=" * 60)
    print("Demo 4: Power Generation vs Attitude Angle")
    print("=" * 60)
    
    sat = create_simple_solar_satellite(
        body_mass=100.0,
        has_left_wing=True,
        has_right_wing=True
    )
    
    # Sun direction
    sun_vector = np.array([1.0, 0, 0])
    
    # Rotate satellite (vary yaw angle)
    yaw_angles = np.linspace(0, 2*np.pi, 37)
    powers = []
    
    print(f"\n[4] Power vs Satellite Yaw Angle:")
    print(f"    Wings deployed at 90° (facing sun at yaw=0)")
    
    for yaw in yaw_angles:
        # Attitude quaternion from yaw
        att = AttitudeDynamics.euler_to_quaternion(0, 0, yaw)
        
        wing_angles = {'left': np.pi/2, 'right': np.pi/2}
        power = sat.compute_power_generation(sun_vector, att, wing_angles)
        powers.append(power / 1000.0)  # kW
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(np.degrees(yaw_angles), powers, linewidth=2, color='blue')
    ax.set_xlabel('Satellite Yaw Angle [deg]', fontsize=12)
    ax.set_ylabel('Power Generation [kW]', fontsize=12)
    ax.set_title('Power Generation vs Attitude Angle (Wings at 90°)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 360)
    ax.set_ylim(0, max(powers)*1.1)
    
    # Mark sun-facing attitude
    ax.axvline(0, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='Sun-facing')
    ax.legend(fontsize=12)
    
    plt.tight_layout()
    plt.savefig('/home/toby/Code/PySpaceDyn/examples/example_24_attitude_power.png', dpi=150)
    print(f"    Plot saved to: examples/example_24_attitude_power.png")
    plt.close()


def demo_mass_analysis():
    """Demonstrate mass breakdown."""
    print("\n" + "=" * 60)
    print("Demo 5: Mass Analysis")
    print("=" * 60)
    
    # Create different configurations
    configs = [
        ("Body only", create_simple_solar_satellite(100.0, False, False)),
        ("Body + 1 Wing", create_simple_solar_satellite(100.0, True, False)),
        ("Body + 2 Wings", create_simple_solar_satellite(100.0, True, True)),
        ("Body + Wings + Arm", create_space_robot_with_solar_wings(100.0, 7, True)),
    ]
    
    print(f"\n[5] Mass Breakdown:")
    print(f"    {'Configuration':<25}  {'Body [kg]':<12}  {'Wings [kg]':<12}  {'Arm [kg]':<12}  {'Total [kg]':<12}")
    print("    " + "-" * 75)
    
    for name, sat in configs:
        body_mass = sat.body_params.mass
        wing_mass = 0
        arm_mass = 0
        
        if sat.left_wing:
            wing_mass += sat.left_wing.get_total_mass()
        if sat.right_wing:
            wing_mass += sat.right_wing.get_total_mass()
        if sat.manipulator:
            arm_mass = sat.manipulator.get_total_mass()
        
        total = body_mass + wing_mass + arm_mass
        
        print(f"    {name:<25}  {body_mass:<12.1f}  {wing_mass:<12.1f}  {arm_mass:<12.1f}  {total:<12.1f}")
    
    # Pie chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Configuration 1: Body + 2 Wings
    sat1 = configs[2][1]
    labels1 = ['Body', 'Left Wing', 'Right Wing']
    sizes1 = [sat1.body_params.mass,
              sat1.left_wing.get_total_mass(),
              sat1.right_wing.get_total_mass()]
    colors1 = ['#4477AA', '#7CB342', '#F39C12']
    ax1.pie(sizes1, labels=labels1, autopct='%1.1f%%', colors=colors1, startangle=90)
    ax1.set_title('Body + 2 Wings', fontsize=12, fontweight='bold')
    
    # Configuration 2: Body + Wings + Arm
    sat2 = configs[3][1]
    labels2 = ['Body', 'Wings', 'Arm']
    wing_mass = sat2.left_wing.get_total_mass() + sat2.right_wing.get_total_mass()
    sizes2 = [sat2.body_params.mass, wing_mass, sat2.manipulator.get_total_mass()]
    colors2 = ['#4477AA', '#7CB342', '#F39C12']
    ax2.pie(sizes2, labels=labels2, autopct='%1.1f%%', colors=colors2, startangle=90)
    ax2.set_title('Body + Wings + Arm', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('/home/toby/Code/PySpaceDyn/examples/example_24_mass_breakdown.png', dpi=150)
    print(f"\n    Plot saved to: examples/example_24_mass_breakdown.png")
    plt.close()


def main():
    """Run all demonstrations."""
    print("\n" + "=" * 60)
    print("Example 24: Solar Array Satellite Demonstration")
    print("=" * 60)
    
    # Run all demos
    demo_simple_satellite()
    demo_space_robot()
    demo_power_generation()
    demo_attitude_dependence()
    demo_mass_analysis()
    
    print("\n" + "=" * 60)
    print("All demonstrations completed!")
    print("=" * 60)
    print("\nGenerated files:")
    print("  - examples/example_24_solar_power.png")
    print("  - examples/example_24_attitude_power.png")
    print("  - examples/example_24_mass_breakdown.png")


if __name__ == "__main__":
    main()
