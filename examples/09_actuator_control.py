"""
Example 09: Actuator Control

This example demonstrates actuator control for space robots.
It shows how to:
1. Create various actuators (ReactionWheel, Thruster, MagneticTorquer)
2. Control attitude with reaction wheels
3. Control position with thrusters
4. Implement momentum management

Author: PySpaceDyn Team
Date: 2026
"""

import numpy as np
import matplotlib.pyplot as plt

from spacedyn.models import SpaceDynState, ModelParameters, LinkParameters
from spacedyn.dynamics import Dynamics
from spacedyn.mujoco.actuators import (
    ReactionWheel, Thruster, MagneticTorquer, ControlMomentGyroscope
)


def create_spacecraft_with_rw():
    """Create a spacecraft model with reaction wheels."""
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


def simulate_rw_attitude_control(
    lp: ModelParameters,
    rw: ReactionWheel,
    duration: float,
    dt: float,
    target_quaternion: np.ndarray
):
    """
    Simulate attitude control with reaction wheel.
    
    Args:
        lp: Model parameters
        rw: Reaction wheel actuator
        duration: Simulation duration (s)
        dt: Time step (s)
        target_quaternion: Target quaternion
        
    Returns:
        Dictionary with simulation data
    """
    n_steps = int(duration / dt)
    
    # Initialize state
    sv = SpaceDynState()
    sv.initialize(lp.num_links, lp.num_joints)
    
    # Set initial attitude (offset from target)
    sv.base_quaternion = np.array([0.9659, 0.0, 0.2588, 0.0])  # 30° offset
    sv.base_angular_velocity = np.array([0.0, 0.0, 0.0])
    
    # PD controller for attitude
    Kp = 50.0  # Proportional gain
    Kd = 20.0  # Derivative gain
    
    # Storage
    times = []
    quaternions = []
    angular_velocities = []
    control_torques = []
    rw_momentums = []
    
    # Simulate
    gravity = np.array([0.0, 0.0, 0.0])
    
    for i in range(n_steps):
        # Store data
        times.append(i * dt)
        quaternions.append(sv.base_quaternion.copy())
        angular_velocities.append(sv.base_angular_velocity.copy())
        rw_momentums.append(rw.get_momentum())
        
        # Compute attitude error
        q_error = quaternion_multiply(
            quaternion_conjugate(sv.base_quaternion),
            target_quaternion
        )
        
        # Extract error axis and angle
        if q_error[0] < 0:
            q_error = -q_error
        
        error_vector = q_error[1:] * np.sign(q_error[0])
        error_angle = 2 * np.arccos(np.abs(q_error[0]))
        
        # PD control
        torque = Kp * error_angle * (error_vector / np.linalg.norm(error_vector)) \
                 - Kd * sv.base_angular_velocity
        
        # Apply to reaction wheel
        rw.update(torque[2], dt)  # Control about z-axis
        control_torques.append(rw.get_torque())
        
        # Integrate dynamics
        sv = Dynamics.f_dyn_rk(lp, sv, dt, gravity)
    
    return {
        'times': np.array(times),
        'quaternions': np.array(quaternions),
        'angular_velocities': np.array(angular_velocities),
        'control_torques': np.array(control_torques),
        'rw_momentums': np.array(rw_momentums)
    }


def simulate_thruster_control(
    lp: ModelParameters,
    thruster: Thruster,
    duration: float,
    dt: float,
    target_position: np.ndarray
):
    """
    Simulate position control with thruster.
    
    Args:
        lp: Model parameters
        thruster: Thruster actuator
        duration: Simulation duration (s)
        dt: Time step (s)
        target_position: Target position
        
    Returns:
        Dictionary with simulation data
    """
    n_steps = int(duration / dt)
    
    # Initialize state
    sv = SpaceDynState()
    sv.initialize(lp.num_links, lp.num_joints)
    
    # Set initial position
    sv.base_position = np.array([0.0, 0.0, 0.0])
    sv.base_velocity = np.array([0.0, 0.0, 0.0])
    sv.base_quaternion = np.array([1.0, 0.0, 0.0, 0.0])
    
    # PD controller
    Kp = 10.0  # Proportional gain
    Kd = 5.0   # Derivative gain
    
    # Storage
    times = []
    positions = []
    velocities = []
    control_forces = []
    fuel_remaining = []
    
    # Simulate
    gravity = np.array([0.0, 0.0, 0.0])
    
    for i in range(n_steps):
        # Store data
        times.append(i * dt)
        positions.append(sv.base_position.copy())
        velocities.append(sv.base_velocity.copy())
        fuel_remaining.append(thruster.get_fuel_remaining())
        
        # Compute position error
        position_error = target_position - sv.base_position
        velocity_error = -sv.base_velocity
        
        # PD control (force along z-axis)
        force_z = Kp * position_error[2] - Kd * velocity_error[2]
        
        # Apply to thruster
        throttle = force_z / thruster.max_force
        thruster.update(throttle, dt)
        control_forces.append(thruster.get_force()[2])
        
        # Apply external force to spacecraft
        external_force = thruster.get_force()
        external_torque = thruster.get_torque()
        
        # Integrate dynamics (simplified)
        sv.base_velocity += external_force / lp.base_params.mass * dt
        sv.base_position += sv.base_velocity * dt
    
    return {
        'times': np.array(times),
        'positions': np.array(positions),
        'velocities': np.array(velocities),
        'control_forces': np.array(control_forces),
        'fuel_remaining': np.array(fuel_remaining)
    }


def simulate_mt_attitude_control(
    lp: ModelParameters,
    mt: MagneticTorquer,
    duration: float,
    dt: float,
    target_quaternion: np.ndarray
):
    """
    Simulate attitude control with magnetic torquer.
    
    Args:
        lp: Model parameters
        mt: Magnetic torquer actuator
        duration: Simulation duration (s)
        dt: Time step (s)
        target_quaternion: Target quaternion
        
    Returns:
        Dictionary with simulation data
    """
    n_steps = int(duration / dt)
    
    # Initialize state
    sv = SpaceDynState()
    sv.initialize(lp.num_links, lp.num_joints)
    
    # Set initial attitude
    sv.base_quaternion = np.array([0.9659, 0.0, 0.2588, 0.0])  # 30° offset
    sv.base_angular_velocity = np.array([0.0, 0.0, 0.0])
    
    # PD controller
    Kp = 1.0  # Lower gains due to magnetic control limitations
    Kd = 5.0
    
    # Storage
    times = []
    quaternions = []
    angular_velocities = []
    magnetic_moments = []
    
    # Simulate
    gravity = np.array([0.0, 0.0, 0.0])
    
    for i in range(n_steps):
        # Store data
        times.append(i * dt)
        quaternions.append(sv.base_quaternion.copy())
        angular_velocities.append(sv.base_angular_velocity.copy())
        magnetic_moments.append(mt.get_magnetic_moment().copy())
        
        # Compute attitude error
        q_error = quaternion_multiply(
            quaternion_conjugate(sv.base_quaternion),
            target_quaternion
        )
        
        if q_error[0] < 0:
            q_error = -q_error
        
        error_vector = q_error[1:] * np.sign(q_error[0])
        error_angle = 2 * np.arccos(np.abs(q_error[0]))
        
        # PD control torque
        torque = Kp * error_angle * (error_vector / np.linalg.norm(error_vector)) \
                 - Kd * sv.base_angular_velocity
        
        # Get magnetic field (simplified, assume circular orbit)
        orbit_angle = i * dt * 0.001  # rad
        B = 50.0 * np.array([np.cos(orbit_angle), 0, np.sin(orbit_angle)])  # µT
        
        # Compute magnetic moment command
        m_command = mt.compute_command(torque, B)
        mt.update(m_command, B)
        
        # Integrate dynamics
        sv = Dynamics.f_dyn_rk(lp, sv, dt, gravity)
    
    return {
        'times': np.array(times),
        'quaternions': np.array(quaternions),
        'angular_velocities': np.array(angular_velocities),
        'magnetic_moments': np.array(magnetic_moments)
    }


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


def quaternion_conjugate(q):
    """Get quaternion conjugate."""
    return np.array([q[0], -q[1], -q[2], -q[3]])


def plot_actuator_results(
    rw_data: dict,
    thruster_data: dict,
    mt_data: dict
):
    """Plot actuator control results."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    fig.suptitle('Actuator Control Results', fontsize=16)
    
    # Reaction wheel: Quaternion error
    ax = axes[0, 0]
    target = np.array([1.0, 0.0, 0.0, 0.0])
    q_error = []
    for q in rw_data['quaternions']:
        q_err = quaternion_multiply(quaternion_conjugate(q), target)
        q_error.append(2 * np.arccos(np.abs(q_err[0])))
    ax.plot(rw_data['times'], np.degrees(q_error))
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Error (deg)')
    ax.set_title('RW Attitude Error')
    ax.grid(True)
    
    # Reaction wheel: Angular velocity
    ax = axes[0, 1]
    ax.plot(rw_data['times'], rw_data['angular_velocities'][:, 0], label='x')
    ax.plot(rw_data['times'], rw_data['angular_velocities'][:, 1], label='y')
    ax.plot(rw_data['times'], rw_data['angular_velocities'][:, 2], label='z')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Angular Velocity (rad/s)')
    ax.set_title('RW Angular Velocity')
    ax.legend()
    ax.grid(True)
    
    # Reaction wheel: Momentum
    ax = axes[0, 2]
    ax.plot(rw_data['times'], rw_data['rw_momentums'])
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Momentum (kg·m²/s)')
    ax.set_title('RW Angular Momentum')
    ax.grid(True)
    
    # Thruster: Position
    ax = axes[1, 0]
    ax.plot(thruster_data['times'], thruster_data['positions'][:, 0], label='x')
    ax.plot(thruster_data['times'], thruster_data['positions'][:, 1], label='y')
    ax.plot(thruster_data['times'], thruster_data['positions'][:, 2], label='z')
    ax.axhline(y=10.0, color='r', linestyle='--', label='Target')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Position (m)')
    ax.set_title('Thruster Position')
    ax.legend()
    ax.grid(True)
    
    # Thruster: Velocity
    ax = axes[1, 1]
    ax.plot(thruster_data['times'], thruster_data['velocities'][:, 2])
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Velocity (m/s)')
    ax.set_title('Thruster Velocity (z-axis)')
    ax.grid(True)
    
    # Thruster: Control force
    ax = axes[1, 2]
    ax.plot(thruster_data['times'], thruster_data['control_forces'])
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Force (N)')
    ax.set_title('Thruster Control Force')
    ax.grid(True)
    
    # Magnetic torquer: Quaternion error
    ax = axes[2, 0]
    q_error = []
    for q in mt_data['quaternions']:
        q_err = quaternion_multiply(quaternion_conjugate(q), target)
        q_error.append(2 * np.arccos(np.abs(q_err[0])))
    ax.plot(mt_data['times'], np.degrees(q_error))
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Error (deg)')
    ax.set_title('MT Attitude Error')
    ax.grid(True)
    
    # Magnetic torquer: Angular velocity
    ax = axes[2, 1]
    ax.plot(mt_data['times'], mt_data['angular_velocities'][:, 0], label='x')
    ax.plot(mt_data['times'], mt_data['angular_velocities'][:, 1], label='y')
    ax.plot(mt_data['times'], mt_data['angular_velocities'][:, 2], label='z')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Angular Velocity (rad/s)')
    ax.set_title('MT Angular Velocity')
    ax.legend()
    ax.grid(True)
    
    # Magnetic torquer: Magnetic moment
    ax = axes[2, 2]
    ax.plot(mt_data['times'], mt_data['magnetic_moments'][:, 0], label='x')
    ax.plot(mt_data['times'], mt_data['magnetic_moments'][:, 1], label='y')
    ax.plot(mt_data['times'], mt_data['magnetic_moments'][:, 2], label='z')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Magnetic Moment (Am²)')
    ax.set_title('MT Magnetic Moment')
    ax.legend()
    ax.grid(True)
    
    plt.tight_layout()
    plt.savefig('/home/toby/Code/PySpaceDyn/examples/example_09_actuator_control.png', dpi=150)
    plt.close()
    print("    Plot saved to: examples/example_09_actuator_control.png")


def main():
    """Main simulation loop."""
    
    print("=" * 60)
    print("Example 09: Actuator Control")
    print("=" * 60)
    
    # Create models
    print("\n[1] Creating spacecraft models...")
    lp = create_spacecraft_with_rw()
    
    # Reaction Wheel Control
    print("\n[2] Reaction Wheel Attitude Control:")
    rw = ReactionWheel(
        name='rw_z',
        max_torque=0.1,
        max_speed=6000.0,
        moment_of_inertia=0.01,
        friction=0.0001
    )
    print(f"    Max torque: {rw.max_torque} Nm")
    print(f"    Max speed: {rw.max_speed} rad/s")
    
    target_quat = np.array([1.0, 0.0, 0.0, 0.0])
    duration = 20.0
    dt = 0.1
    
    rw_data = simulate_rw_attitude_control(lp, rw, duration, dt, target_quat)
    final_error = np.degrees(2 * np.arccos(np.abs(
        quaternion_multiply(quaternion_conjugate(rw_data['quaternions'][-1]), target_quat)[0]
    )))
    print(f"    Final attitude error: {final_error:.2f} deg")
    
    # Thruster Control
    print("\n[3] Thruster Position Control:")
    thruster = Thruster(
        name='thruster_z',
        max_force=10.0,
        position=np.array([0.5, 0, 0]),
        direction=np.array([0, 0, 1]),
        specific_impulse=300.0,
        efficiency=0.95
    )
    print(f"    Max force: {thruster.max_force} N")
    print(f"    Specific impulse: {thruster.isp} s")
    
    target_pos = np.array([0.0, 0.0, 10.0])
    thruster_data = simulate_thruster_control(lp, thruster, duration, dt, target_pos)
    print(f"    Final position: {thruster_data['positions'][-1]}")
    print(f"    Fuel remaining: {thruster_data['fuel_remaining'][-1]:.3f} kg")
    
    # Magnetic Torquer Control
    print("\n[4] Magnetic Torquer Attitude Control:")
    mt = MagneticTorquer(
        name='mt_xyz',
        max_magnetic_moment=10.0,
        area=0.1,
        turns=1000
    )
    print(f"    Max magnetic moment: {mt.max_moment} Am²")
    
    mt_data = simulate_mt_attitude_control(lp, mt, duration, dt, target_quat)
    final_error = np.degrees(2 * np.arccos(np.abs(
        quaternion_multiply(quaternion_conjugate(mt_data['quaternions'][-1]), target_quat)[0]
    )))
    print(f"    Final attitude error: {final_error:.2f} deg")
    
    # Plot results
    print("\n[5] Creating plots...")
    plot_actuator_results(rw_data, thruster_data, mt_data)
    
    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
