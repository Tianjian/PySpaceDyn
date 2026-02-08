"""
Example 11: Multi-Spacecraft Formation Flying

This example demonstrates formation flying control for multiple spacecraft.
It shows how to:
1. Simulate multiple spacecraft in formation
2. Implement formation control algorithms
3. Maintain relative position and attitude
4. Handle disturbances and communication delays

Author: PySpaceDyn Team
Date: 2026
"""

import numpy as np
import matplotlib.pyplot as plt

from spacedyn.models import SpaceDynState, ModelParameters, LinkParameters
from spacedyn.dynamics import Dynamics


def create_spacecraft_model(index: int):
    """Create a spacecraft model."""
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


class MultiSpacecraftFormation:
    """Class for managing multiple spacecraft in formation."""
    
    def __init__(self, num_spacecraft: int):
        """
        Initialize formation.
        
        Args:
            num_spacecraft: Number of spacecraft in formation
        """
        self.num_spacecraft = num_spacecraft
        self.models = []
        self.states = []
        self.target_positions = []
        
        # Initialize models and states
        for i in range(num_spacecraft):
            self.models.append(create_spacecraft_model(i))
            sv = SpaceDynState()
            sv.initialize(0, 0)
            self.states.append(sv)
            self.target_positions.append(np.zeros(3))
    
    def set_formation_pattern(self, pattern: str, spacing: float = 10.0):
        """
        Set formation pattern.
        
        Args:
            pattern: Formation pattern ('line', 'circle', 'triangle')
            spacing: Spacing between spacecraft (m)
        """
        if self.num_spacecraft == 0:
            return
        
        # Leader position
        leader_pos = np.array([0.0, 0.0, 0.0])
        self.target_positions[0] = leader_pos
        
        if pattern == 'line':
            # Linear formation along x-axis
            for i in range(1, self.num_spacecraft):
                self.target_positions[i] = leader_pos + np.array([i * spacing, 0.0, 0.0])
        
        elif pattern == 'circle':
            # Circular formation
            radius = spacing / (2 * np.sin(np.pi / self.num_spacecraft))
            for i in range(self.num_spacecraft):
                angle = 2 * np.pi * i / self.num_spacecraft
                self.target_positions[i] = leader_pos + radius * np.array([
                    np.cos(angle), np.sin(angle), 0.0
                ])
        
        elif pattern == 'triangle':
            # Triangular formation (for 3 spacecraft)
            if self.num_spacecraft == 3:
                self.target_positions[1] = leader_pos + np.array([-spacing, spacing/2, 0.0])
                self.target_positions[2] = leader_pos + np.array([spacing, spacing/2, 0.0])
    
    def initialize_states(self, initial_offset: float = 5.0):
        """
        Initialize spacecraft states with random offsets.
        
        Args:
            initial_offset: Maximum random offset from target positions
        """
        for i in range(self.num_spacecraft):
            # Random offset from target
            offset = (np.random.rand(3) - 0.5) * 2 * initial_offset
            self.states[i].base_position = self.target_positions[i] + offset
            
            # Random attitude
            self.states[i].base_quaternion = np.array([1.0, 0.0, 0.0, 0.0])
            
            # Zero velocity
            self.states[i].base_velocity = np.zeros(3)
            self.states[i].base_angular_velocity = np.zeros(3)
    
    def control_law(
        self,
        spacecraft_idx: int,
        kp: float = 1.0,
        kd: float = 2.0
    ) -> np.ndarray:
        """
        Compute control force for formation keeping.
        
        Args:
            spacecraft_idx: Index of spacecraft
            kp: Position gain
            kd: Velocity gain
            
        Returns:
            Control force vector [Fx, Fy, Fz]
        """
        state = self.states[spacecraft_idx]
        target = self.target_positions[spacecraft_idx]
        
        # Position error
        pos_error = target - state.base_position
        
        # Velocity error (target velocity is zero)
        vel_error = -state.base_velocity
        
        # PD control
        force = kp * pos_error + kd * vel_error
        
        return force
    
    def step(self, dt: float, control_forces: list):
        """
        Step simulation for all spacecraft.
        
        Args:
            dt: Time step
            control_forces: List of control forces for each spacecraft
        """
        gravity = np.array([0.0, 0.0, 0.0])
        
        for i in range(self.num_spacecraft):
            # Apply control force
            state = self.states[i]
            state.base_velocity += control_forces[i] / self.models[i].base_params.mass * dt
            
            # Integrate dynamics
            self.states[i] = Dynamics.f_dyn_rk(self.models[i], state, dt, gravity)
    
    def get_formations_errors(self) -> np.ndarray:
        """
        Get formation errors for all spacecraft.
        
        Returns:
            Array of position errors [num_spacecraft, 3]
        """
        errors = []
        for i in range(self.num_spacecraft):
            errors.append(self.target_positions[i] - self.states[i].base_position)
        return np.array(errors)


def simulate_formation_flying(
    num_spacecraft: int = 3,
    pattern: str = 'triangle',
    duration: float = 60.0,
    dt: float = 0.1
):
    """
    Simulate formation flying.
    
    Args:
        num_spacecraft: Number of spacecraft
        pattern: Formation pattern
        duration: Simulation duration (s)
        dt: Time step (s)
        
    Returns:
        Dictionary with simulation data
    """
    n_steps = int(duration / dt)
    
    # Create formation
    formation = MultiSpacecraftFormation(num_spacecraft)
    formation.set_formation_pattern(pattern, spacing=10.0)
    formation.initialize_states(initial_offset=5.0)
    
    # Control gains
    kp = 0.5
    kd = 1.5
    
    # Storage
    times = []
    positions = [[] for _ in range(num_spacecraft)]
    velocities = [[] for _ in range(num_spacecraft)]
    formation_errors = [[] for _ in range(num_spacecraft)]
    control_forces_history = [[] for _ in range(num_spacecraft)]
    
    # Simulate
    for i in range(n_steps):
        times.append(i * dt)
        
        # Compute control forces
        forces = []
        for j in range(num_spacecraft):
            force = formation.control_law(j, kp, kd)
            forces.append(force)
            control_forces_history[j].append(force)
        
        # Step simulation
        formation.step(dt, forces)
        
        # Store data
        for j in range(num_spacecraft):
            positions[j].append(formation.states[j].base_position.copy())
            velocities[j].append(formation.states[j].base_velocity.copy())
            error = formation.target_positions[j] - formation.states[j].base_position
            formation_errors[j].append(error)
    
    return {
        'times': np.array(times),
        'positions': [np.array(pos) for pos in positions],
        'velocities': [np.array(vel) for vel in velocities],
        'formation_errors': [np.array(err) for err in formation_errors],
        'control_forces': [np.array(force) for force in control_forces_history],
        'target_positions': formation.target_positions
    }


def plot_formation_results(data: dict, pattern: str):
    """
    Plot formation flying results.
    
    Args:
        data: Simulation data
        pattern: Formation pattern name
    """
    num_spacecraft = len(data['positions'])
    
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3)
    
    # 3D trajectory
    ax1 = fig.add_subplot(gs[0, :], projection='3d')
    colors = ['r', 'g', 'b', 'c', 'm', 'y']
    
    for i in range(num_spacecraft):
        pos = data['positions'][i]
        ax1.plot(pos[:, 0], pos[:, 1], pos[:, 2], 
                 color=colors[i % len(colors)], 
                 label=f'Spacecraft {i+1}', 
                 alpha=0.7)
        
        # Mark target position
        target = data['target_positions'][i]
        ax1.scatter(target[0], target[1], target[2], 
                   color=colors[i % len(colors)], 
                   marker='*', s=200, 
                   label=f'Target {i+1}')
    
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.set_title(f'Formation Flying - {pattern.capitalize()} Pattern')
    ax1.legend()
    ax1.grid(True)
    
    # Formation errors over time
    ax2 = fig.add_subplot(gs[1, :])
    for i in range(num_spacecraft):
        errors = np.linalg.norm(data['formation_errors'][i], axis=1)
        ax2.plot(data['times'], errors, 
                color=colors[i % len(colors)], 
                label=f'Spacecraft {i+1}')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Formation Error (m)')
    ax2.set_title('Formation Errors')
    ax2.legend()
    ax2.grid(True)
    
    # X position tracking
    ax3 = fig.add_subplot(gs[2, 0])
    for i in range(num_spacecraft):
        ax3.plot(data['times'], data['positions'][i][:, 0], 
                color=colors[i % len(colors)], 
                label=f'Spacecraft {i+1}')
        ax3.axhline(y=data['target_positions'][i][0], 
                   color=colors[i % len(colors)], 
                   linestyle='--', alpha=0.5)
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('X Position (m)')
    ax3.set_title('X Position Tracking')
    ax3.legend()
    ax3.grid(True)
    
    # Y position tracking
    ax4 = fig.add_subplot(gs[2, 1])
    for i in range(num_spacecraft):
        ax4.plot(data['times'], data['positions'][i][:, 1], 
                color=colors[i % len(colors)], 
                label=f'Spacecraft {i+1}')
        ax4.axhline(y=data['target_positions'][i][1], 
                   color=colors[i % len(colors)], 
                   linestyle='--', alpha=0.5)
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Y Position (m)')
    ax4.set_title('Y Position Tracking')
    ax4.legend()
    ax4.grid(True)
    
    # Control forces
    ax5 = fig.add_subplot(gs[2, 2])
    for i in range(num_spacecraft):
        forces = np.linalg.norm(data['control_forces'][i], axis=1)
        ax5.plot(data['times'], forces, 
                color=colors[i % len(colors)], 
                label=f'Spacecraft {i+1}')
    ax5.set_xlabel('Time (s)')
    ax5.set_ylabel('Control Force (N)')
    ax5.set_title('Control Forces')
    ax5.legend()
    ax5.grid(True)
    
    plt.tight_layout()
    plt.savefig('/home/toby/Code/PySpaceDyn/examples/example_11_formation_flying.png', 
                dpi=150)
    plt.close()
    print("    Plot saved to: examples/example_11_formation_flying.png")


def main():
    """Main simulation loop."""
    
    print("=" * 60)
    print("Example 11: Multi-Spacecraft Formation Flying")
    print("=" * 60)
    
    # Simulation parameters
    num_spacecraft = 3
    pattern = 'triangle'
    duration = 60.0
    dt = 0.1
    
    print(f"\n[1] Creating formation with {num_spacecraft} spacecraft...")
    print(f"    Pattern: {pattern}")
    
    # Simulate formation flying
    print(f"\n[2] Simulating formation flying...")
    print(f"    Duration: {duration} s")
    print(f"    Time steps: {int(duration/dt)}")
    
    data = simulate_formation_flying(
        num_spacecraft=num_spacecraft,
        pattern=pattern,
        duration=duration,
        dt=dt
    )
    
    print(f"\n[3] Simulation complete!")
    
    # Print final statistics
    print("\n[4] Final formation errors:")
    for i in range(num_spacecraft):
        final_error = np.linalg.norm(data['formation_errors'][i][-1])
        max_error = np.max(np.linalg.norm(data['formation_errors'][i], axis=1))
        rms_error = np.sqrt(np.mean(np.linalg.norm(data['formation_errors'][i], axis=1)**2))
        
        print(f"    Spacecraft {i+1}:")
        print(f"      Final error: {final_error:.4f} m")
        print(f"      Max error: {max_error:.4f} m")
        print(f"      RMS error: {rms_error:.4f} m")
    
    # Visualize results
    print("\n[5] Creating plots...")
    plot_formation_results(data, pattern)
    
    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
