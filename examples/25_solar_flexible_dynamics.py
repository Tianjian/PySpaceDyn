"""
Example 25: Solar Array Flexible Dynamics Simulation

Demonstrates flexible dynamics of solar arrays during deployment and operation.
Shows modal analysis, vibration response, and active vibration suppression.
"""

import numpy as np
import matplotlib.pyplot as plt
from spacedyn.models import (
    SolarWingConfig,
    create_simple_solar_satellite
)
from spacedyn.flexible import FlexibleBody, ModalAnalysis
from spacedyn.mujoco import SolarArrayVisualization


def example_flexible_dynamics():
    """Example: Solar array flexible dynamics simulation"""
    
    print("=" * 60)
    print("Example 25: Solar Array Flexible Dynamics")
    print("=" * 60)
    
    # Create solar wing configuration
    wing_config = SolarWingConfig(
        position=np.array([1.0, 0, 0]),
        axis="right",
        num_panels=2,
        panel_length=5.0,
        panel_width=2.0,
        panel_thickness=0.02,
        material_density=2700.0,
        elastic_modulus=69e9,
        is_flexible=True,
        num_modes=5,
        efficiency=0.28
    )
    
    print(f"\nSolar Wing Configuration:")
    print(f"  Panels: {wing_config.num_panels} × {wing_config.panel_length}m × {wing_config.panel_width}m")
    print(f"  Total area: {wing_config.num_panels * wing_config.panel_length * wing_config.panel_width:.1f} m²")
    print(f"  Total mass: {wing_config.get_total_mass():.1f} kg")
    
    # Perform modal analysis
    print(f"\nPerforming modal analysis...")
    modal = ModalAnalysis(num_modes=wing_config.num_modes)
    
    wing_length = wing_config.num_panels * wing_config.panel_length
    
    # Compute mode shapes (simplified Euler-Bernoulli beam)
    mode_shapes = []
    frequencies = []
    
    for i in range(wing_config.num_modes):
        # Mode number (starting from 1)
        n = i + 1
        
        # Natural frequency for cantilever beam
        # omega_n = (beta_n * L)^2 * sqrt(EI / (rho * A * L^4))
        beta_L = (2*n - 1) * np.pi / 2  # First mode: 1.875, second: 4.694, etc.
        
        # Beam properties
        I = (wing_config.panel_width * wing_config.panel_thickness**3) / 12  # Moment of inertia
        A = wing_config.panel_width * wing_config.panel_thickness  # Cross-sectional area
        rho = wing_config.material_density
        E = wing_config.elastic_modulus
        
        # Natural frequency (rad/s)
        omega_n = (beta_L**2) * np.sqrt(E * I / (rho * A * wing_length**4))
        
        # Convert to Hz
        freq = omega_n / (2 * np.pi)
        frequencies.append(freq)
        
        # Mode shape (normalized)
        x = np.linspace(0, 1, 100)
        # Cantilever beam mode shape
        mode_shape = (np.cosh(beta_L * x) - np.cos(beta_L * x)) - \
                    ((np.cosh(beta_L) + np.cos(beta_L)) / (np.sinh(beta_L) + np.sin(beta_L))) * \
                    (np.sinh(beta_L * x) - np.sin(beta_L * x))
        mode_shape = mode_shape / np.max(np.abs(mode_shape))  # Normalize
        mode_shapes.append(mode_shape)
        
        print(f"  Mode {n}: {freq:.2f} Hz")
    
    # Simulate deployment with vibration
    print(f"\nSimulating deployment with vibration...")
    
    dt = 0.01
    duration = 120
    time = np.arange(0, duration, dt)
    num_steps = len(time)
    
    # Deployment trajectory (S-curve)
    max_angle = np.pi
    deployment_time = 60
    
    angle = np.zeros(num_steps)
    velocity = np.zeros(num_steps)
    
    for i, t in enumerate(time):
        if t <= deployment_time:
            # S-curve deployment
            s = t / deployment_time
            angle[i] = max_angle * (3*s**2 - 2*s**3)
            velocity[i] = max_angle * (6*s - 6*s**2) / deployment_time
        else:
            angle[i] = max_angle
            velocity[i] = 0
    
    # Compute vibration response
    vibrations = [np.zeros(num_steps) for _ in range(wing_config.num_modes)]
    
    # Initial modal states
    modal_displacement = [0.0] * wing_config.num_modes
    modal_velocity = [0.0] * wing_config.num_modes
    
    # Modal damping ratios
    zeta = 0.02  # 2% damping
    
    # Simulate modal dynamics
    for i in range(1, num_steps):
        # Excitation from deployment acceleration
        acceleration = (velocity[i] - velocity[i-1]) / dt
        
        for mode_idx in range(wing_config.num_modes):
            omega_n = 2 * np.pi * frequencies[mode_idx]
            
            # Mode participation factor (decreasing with mode number)
            participation = 1.0 / (mode_idx + 1)**2
            
            # Modal equation: q_ddot + 2*zeta*omega_n*q_dot + omega_n^2*q = F(t)
            # Excitation from deployment
            forcing = participation * abs(acceleration) * 0.01
            
            # Symplectic Euler integration
            q_ddot = forcing - 2*zeta*omega_n*modal_velocity[mode_idx] - omega_n**2*modal_displacement[mode_idx]
            
            modal_velocity[mode_idx] += q_ddot * dt
            modal_displacement[mode_idx] += modal_velocity[mode_idx] * dt
            
            vibrations[mode_idx][i] = modal_displacement[mode_idx]
    
    # Compute tip displacement
    tip_displacement = np.zeros(num_steps)
    for i in range(num_steps):
        for mode_idx in range(wing_config.num_modes):
            tip_displacement[i] += vibrations[mode_idx][i] * mode_shapes[mode_idx][-1]
    
    print(f"  Max tip displacement: {np.max(np.abs(tip_displacement))*1000:.2f} mm")
    print(f"  RMS tip displacement: {np.sqrt(np.mean(tip_displacement**2))*1000:.2f} mm")
    
    # Create visualization
    print(f"\nGenerating visualizations...")
    viz = SolarArrayVisualization()
    
    # Plot mode shapes
    viz.plot_flexible_mode(
        mode_shapes,
        frequencies,
        wing_length,
        save_path='example_25_flexible_modes.png'
    )
    
    # Plot deployment with vibration
    wing_data = {
        'right_wing': angle
    }
    
    # Add vibration to angle (visual representation)
    angle_with_vibration = angle.copy()
    for mode_idx in range(wing_config.num_modes):
        angle_with_vibration += vibrations[mode_idx] * 0.01
    
    viz.plot_deployment_sequence(
        time,
        {'right_wing': angle_with_vibration},
        {'right_wing': velocity},
        save_path='example_25_deployment_with_vibration.png'
    )
    
    # Plot vibration time history
    vibration_dict = {'right_wing': vibrations}
    viz.plot_vibration_time_history(
        time,
        vibration_dict,
        save_path='example_25_vibration_history.png'
    )
    
    # Plot tip displacement
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(time, tip_displacement * 1000, color='red', linewidth=1.5)
    ax.set_xlabel('Time [s]', fontsize=11)
    ax.set_ylabel('Tip Displacement [mm]', fontsize=11)
    ax.set_title('Solar Wing Tip Vibration During Deployment', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('example_25_tip_vibration.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Frequency spectrum
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Compute FFT of tip displacement
    fft_result = np.fft.fft(tip_displacement)
    fft_freqs = np.fft.fftfreq(num_steps, dt)
    
    # Plot only positive frequencies
    positive_mask = fft_freqs > 0
    ax.semilogy(fft_freqs[positive_mask], np.abs(fft_result[positive_mask]), 
               color='blue', linewidth=1.5)
    ax.set_xlabel('Frequency [Hz]', fontsize=11)
    ax.set_ylabel('Amplitude', fontsize=11)
    ax.set_title('Vibration Frequency Spectrum', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')
    
    # Mark natural frequencies
    for i, freq in enumerate(frequencies):
        if freq < fft_freqs[positive_mask].max():
            ax.axvline(freq, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
            ax.text(freq, ax.get_ylim()[1]*0.9, f'Mode {i+1}',
                   rotation=90, va='top', fontsize=9, color='red')
    
    plt.tight_layout()
    plt.savefig('example_25_frequency_spectrum.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nSimulation complete!")
    print(f"  Generated visualizations:")
    print(f"    - example_25_flexible_modes.png")
    print(f"    - example_25_deployment_with_vibration.png")
    print(f"    - example_25_vibration_history.png")
    print(f"    - example_25_tip_vibration.png")
    print(f"    - example_25_frequency_spectrum.png")


def example_vibration_suppression():
    """Example: Active vibration suppression"""
    
    print("\n" + "=" * 60)
    print("Vibration Suppression Demo")
    print("=" * 60)
    
    from spacedyn.control import VibrationSuppressor
    
    # Create vibration suppressor
    suppressor = VibrationSuppressor(num_modes=3)
    
    dt = 0.01
    duration = 30
    time = np.arange(0, duration, dt)
    
    # Simulate initial vibration
    num_modes = 3
    vibration = np.zeros((num_modes, len(time)))
    
    # Initial modal states (excited by deployment)
    modal_states = np.array([
        [0.1, 0.0],   # Mode 1: displacement, velocity
        [0.05, 0.0],  # Mode 2
        [0.02, 0.0]   # Mode 3
    ])
    
    # Natural frequencies (simplified)
    frequencies = [0.5, 1.2, 2.8]  # Hz
    zeta = 0.02  # Damping ratio
    
    # Simulate without suppression
    for i in range(1, len(time)):
        for mode_idx in range(num_modes):
            omega = 2 * np.pi * frequencies[mode_idx]
            
            # Free vibration
            q_ddot = -2*zeta*omega*modal_states[mode_idx, 1] - omega**2*modal_states[mode_idx, 0]
            modal_states[mode_idx, 1] += q_ddot * dt
            modal_states[mode_idx, 0] += modal_states[mode_idx, 1] * dt
            vibration[mode_idx, i] = modal_states[mode_idx, 0]
    
    # Simulate with suppression
    vibration_suppressed = np.zeros((num_modes, len(time)))
    modal_states = np.array([
        [0.1, 0.0],
        [0.05, 0.0],
        [0.02, 0.0]
    ])
    
    for i in range(1, len(time)):
        # Get current modal states
        current_displacement = modal_states[:, 0]
        current_velocity = modal_states[:, 1]
        
        # Compute suppression torques
        torques = suppressor.compute_suppression_torques(
            modal_states=current_displacement,
            modal_velocities=current_velocity,
            target_states=np.zeros(num_modes)
        )
        
        # Apply suppression (simplified)
        for mode_idx in range(num_modes):
            omega = 2 * np.pi * frequencies[mode_idx]
            
            # Damping with suppression
            zeta_eff = zeta + 0.1  # Add active damping
            
            q_ddot = torques[mode_idx] - 2*zeta_eff*omega*modal_states[mode_idx, 1] - omega**2*modal_states[mode_idx, 0]
            modal_states[mode_idx, 1] += q_ddot * dt
            modal_states[mode_idx, 0] += modal_states[mode_idx, 1] * dt
            vibration_suppressed[mode_idx, i] = modal_states[mode_idx, 0]
    
    # Compare results
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    for mode_idx in range(num_modes):
        axes[mode_idx].plot(time, vibration[mode_idx, :]*1000, 
                          'r--', linewidth=1.5, label='Without suppression')
        axes[mode_idx].plot(time, vibration_suppressed[mode_idx, :]*1000,
                          'b-', linewidth=2, label='With suppression')
        axes[mode_idx].set_ylabel('Amplitude [mm]', fontsize=11)
        axes[mode_idx].set_title(f'Mode {mode_idx + 1}: {frequencies[mode_idx]} Hz', 
                               fontsize=11, fontweight='bold')
        axes[mode_idx].grid(True, alpha=0.3)
        axes[mode_idx].legend(loc='best')
    
    axes[-1].set_xlabel('Time [s]', fontsize=11)
    plt.tight_layout()
    plt.savefig('example_25_vibration_suppression.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Compute settling times
    def settling_time(signal, threshold=0.01):
        """Compute settling time to threshold"""
        max_val = np.max(np.abs(signal))
        threshold_val = max_val * threshold
        for i in range(len(signal)-1, 0, -1):
            if np.abs(signal[i]) > threshold_val:
                return time[i]
        return 0
    
    print(f"\nSettling Time Comparison:")
    for mode_idx in range(num_modes):
        t_without = settling_time(vibration[mode_idx, :])
        t_with = settling_time(vibration_suppressed[mode_idx, :])
        improvement = (1 - t_with / t_without) * 100 if t_without > 0 else 0
        print(f"  Mode {mode_idx+1}: {t_without:.1f}s → {t_with:.1f}s ({improvement:.1f}% improvement)")
    
    print(f"\nGenerated visualization:")
    print(f"  - example_25_vibration_suppression.png")


if __name__ == '__main__':
    example_flexible_dynamics()
    example_vibration_suppression()
