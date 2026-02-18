"""
Solar Array Visualization Module

Provides visualization tools for solar array deployment, power generation,
and flexible dynamics simulation results.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from enum import Enum


class PlotType(Enum):
    """Plot types for solar array visualization"""
    DEPLOYMENT_ANGLE = "deployment_angle"
    DEPLOYMENT_VELOCITY = "deployment_velocity"
    VIBRATION = "vibration"
    POWER = "power"
    TORQUE = "torque"
    ATTITUDE = "attitude"


@dataclass
class TimeSeriesData:
    """Container for time series data"""
    time: np.ndarray
    data: np.ndarray
    label: str
    color: str = 'blue'
    linestyle: str = '-'


class SolarArrayVisualization:
    """Visualization tools for solar array simulations"""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize visualization
        
        Args:
            figsize: Figure size (width, height)
        """
        self.figsize = figsize
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
                      '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
        self.time_series_data = []
        
    @staticmethod
    def create_solar_cell_texture_xml(cell_size: float = 0.1) -> str:
        """
        Generate MuJoCo XML for solar cell texture
        
        Args:
            cell_size: Size of individual solar cell [m]
            
        Returns:
            MuJoCo XML texture definition
        """
        repeat_count = int(1.0 / cell_size)
        
        xml = f'''    <!-- Solar Cell Texture -->
    <texture name="solar_cell" type="2d" builtin="checker" 
            width="64" height="64" rgb1="0.2 0.2 0.2" rgb2="0.1 0.1 0.1" />
    <material name="solar_mat" texture="solar_cell" 
            texrepeat="{repeat_count} {repeat_count}" 
            rgba="0.2 0.3 0.8 1" />
    <material name="solar_mat_folded" rgba="0.3 0.3 0.9 1" />'''
        
        return xml
    
    def plot_deployment_sequence(
        self,
        times: np.ndarray,
        wing_angles: Dict[str, np.ndarray],
        wing_velocities: Optional[Dict[str, np.ndarray]] = None,
        power: Optional[np.ndarray] = None,
        torques: Optional[Dict[str, np.ndarray]] = None,
        save_path: str = 'solar_deployment.png'
    ):
        """
        Plot solar wing deployment sequence
        
        Args:
            times: Time array [s]
            wing_angles: Dictionary of wing angles {wing_name: angles [rad]}
            wing_velocities: Dictionary of wing velocities [rad/s]
            power: Power generation array [W]
            torques: Dictionary of deployment torques [Nm]
            save_path: Path to save figure
        """
        num_plots = 1
        if wing_velocities is not None:
            num_plots += 1
        if power is not None:
            num_plots += 1
        if torques is not None:
            num_plots += 1
            
        fig, axes = plt.subplots(num_plots, 1, figsize=self.figsize)
        if num_plots == 1:
            axes = [axes]
        
        plot_idx = 0
        
        # Deployment angles
        ax = axes[plot_idx]
        for i, (wing_name, angles) in enumerate(wing_angles.items()):
            ax.plot(times, np.degrees(angles), 
                   label=f'{wing_name} wing', 
                   color=self.colors[i % len(self.colors)],
                   linewidth=2)
        ax.set_ylabel('Deployment Angle [deg]', fontsize=11)
        ax.set_title('Solar Wing Deployment Sequence', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best')
        plot_idx += 1
        
        # Velocities
        if wing_velocities is not None:
            ax = axes[plot_idx]
            for i, (wing_name, velocities) in enumerate(wing_velocities.items()):
                ax.plot(times, np.degrees(velocities),
                       label=f'{wing_name} wing velocity',
                       color=self.colors[i % len(self.colors)],
                       linestyle='--',
                       linewidth=1.5)
            ax.set_ylabel('Velocity [deg/s]', fontsize=11)
            ax.grid(True, alpha=0.3)
            ax.legend(loc='best')
            plot_idx += 1
        
        # Power
        if power is not None:
            ax = axes[plot_idx]
            ax.plot(times, power, color='green', linewidth=2)
            ax.set_ylabel('Power Generation [W]', fontsize=11)
            ax.fill_between(times, 0, power, color='green', alpha=0.2)
            ax.grid(True, alpha=0.3)
            plot_idx += 1
        
        # Torques
        if torques is not None:
            ax = axes[plot_idx]
            for i, (wing_name, torque) in enumerate(torques.items()):
                ax.plot(times, torque,
                       label=f'{wing_name} wing torque',
                       color=self.colors[i % len(self.colors)],
                       linestyle=':',
                       linewidth=1.5)
            ax.set_ylabel('Torque [Nm]', fontsize=11)
            ax.set_xlabel('Time [s]', fontsize=11)
            ax.grid(True, alpha=0.3)
            ax.legend(loc='best')
        elif plot_idx < len(axes):
            axes[plot_idx].set_xlabel('Time [s]', fontsize=11)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved deployment plot to {save_path}")
    
    def plot_flexible_mode(
        self,
        mode_shapes: List[np.ndarray],
        frequencies: List[float],
        wing_length: float,
        save_path: str = 'flexible_modes.png'
    ):
        """
        Visualize flexible vibration modes
        
        Args:
            mode_shapes: List of mode shape arrays
            frequencies: List of natural frequencies [Hz]
            wing_length: Total wing length [m]
            save_path: Path to save figure
        """
        num_modes = len(mode_shapes)
        cols = 2
        rows = (num_modes + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(14, 3 * rows))
        if rows == 1:
            axes = axes.reshape(1, -1)
        
        for i in range(num_modes):
            row = i // cols
            col = i % cols
            ax = axes[row, col]
            
            mode_shape = mode_shapes[i]
            freq = frequencies[i]
            
            # Create fine x array for smooth plotting
            x = np.linspace(0, wing_length, 500)
            y = np.interp(x, np.linspace(0, wing_length, len(mode_shape)), mode_shape)
            
            # Normalize mode shape for visualization
            if np.max(np.abs(y)) > 0:
                y = y / np.max(np.abs(y)) * 0.1
            
            # Plot mode shape
            ax.plot(x, y, color=self.colors[i % len(self.colors)], 
                   linewidth=2.5, label=f'Mode {i+1}')
            ax.fill_between(x, 0, y, color=self.colors[i % len(self.colors)], alpha=0.2)
            ax.axhline(0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
            
            ax.set_xlabel('Position along wing [m]', fontsize=10)
            ax.set_ylabel('Normalized displacement', fontsize=10)
            ax.set_title(f'Mode {i+1}: {freq:.2f} Hz', fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='best')
        
        # Hide empty subplots
        for i in range(num_modes, rows * cols):
            row = i // cols
            col = i % cols
            axes[row, col].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved mode shapes to {save_path}")
    
    def plot_vibration_time_history(
        self,
        times: np.ndarray,
        vibrations: Dict[str, List[np.ndarray]],
        save_path: str = 'vibration_history.png'
    ):
        """
        Plot vibration time history for multiple modes
        
        Args:
            times: Time array [s]
            vibrations: Dictionary of {wing_name: [mode1, mode2, ...]}
            save_path: Path to save figure
        """
        wings = list(vibrations.keys())
        num_modes = len(vibrations[wings[0]])
        
        fig, axes = plt.subplots(num_modes, len(wings), 
                                 figsize=(4 * len(wings), 3 * num_modes))
        
        if len(wings) == 1:
            axes = axes.reshape(-1, 1)
        if num_modes == 1:
            axes = axes.reshape(1, -1)
        
        for mode_idx in range(num_modes):
            for wing_idx, wing_name in enumerate(wings):
                ax = axes[mode_idx, wing_idx]
                
                vibration = vibrations[wing_name][mode_idx]
                ax.plot(times, vibration * 1e3,  # Convert to mm
                       color=self.colors[mode_idx % len(self.colors)],
                       linewidth=1)
                
                ax.set_ylabel('Amplitude [mm]', fontsize=10)
                ax.set_xlabel('Time [s]', fontsize=10)
                ax.grid(True, alpha=0.3)
                
                if wing_idx == 0:
                    ax.text(0.02, 0.95, f'Mode {mode_idx + 1}',
                           transform=ax.transAxes, fontsize=10, fontweight='bold')
                if mode_idx == 0:
                    ax.set_title(f'{wing_name} wing', fontsize=11, fontweight='bold')
        
        plt.suptitle('Vibration Time History', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved vibration history to {save_path}")
    
    def plot_power_generation(
        self,
        times: np.ndarray,
        power: np.ndarray,
        sun_angles: Optional[np.ndarray] = None,
        target_power: Optional[float] = None,
        save_path: str = 'power_generation.png'
    ):
        """
        Plot power generation analysis
        
        Args:
            times: Time array [s]
            power: Power generation array [W]
            sun_angles: Sun incidence angles [deg]
            target_power: Target power for reference [W]
            save_path: Path to save figure
        """
        fig = plt.figure(figsize=self.figsize)
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
        
        # Power time series
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(times, power, color='green', linewidth=2, label='Power')
        ax1.fill_between(times, 0, power, color='green', alpha=0.2)
        
        if target_power is not None:
            ax1.axhline(target_power, color='red', linestyle='--', 
                       linewidth=1.5, label=f'Target: {target_power:.1f} W')
        
        ax1.set_ylabel('Power [W]', fontsize=11)
        ax1.set_title('Power Generation', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='best')
        
        # Power histogram
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.hist(power, bins=30, color='green', alpha=0.6, edgecolor='black')
        ax2.axvline(np.mean(power), color='red', linestyle='--', 
                   linewidth=2, label=f'Mean: {np.mean(power):.1f} W')
        ax2.set_xlabel('Power [W]', fontsize=10)
        ax2.set_ylabel('Frequency', fontsize=10)
        ax2.set_title('Power Distribution', fontsize=11, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc='best')
        
        # Cumulative power
        ax3 = fig.add_subplot(gs[1, 1])
        cumulative_energy = np.cumsum(power) * (times[1] - times[0])
        ax3.plot(times, cumulative_energy / 3600, color='orange', linewidth=2)
        ax3.fill_between(times, 0, cumulative_energy / 3600, color='orange', alpha=0.2)
        ax3.set_xlabel('Time [s]', fontsize=10)
        ax3.set_ylabel('Cumulative Energy [Wh]', fontsize=10)
        ax3.set_title('Cumulative Energy', fontsize=11, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        plt.suptitle('Power Generation Analysis', fontsize=14, fontweight='bold')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved power analysis to {save_path}")
    
    def plot_attitude_dependence(
        self,
        attitude_angles: np.ndarray,
        power: np.ndarray,
        sun_vector: np.ndarray,
        save_path: str = 'attitude_dependence.png'
    ):
        """
        Plot power dependence on attitude
        
        Args:
            attitude_angles: Attitude angles [rad] (yaw, pitch, roll)
            power: Power corresponding to each attitude [W]
            sun_vector: Sun direction in ECI frame
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Power vs yaw
        axes[0, 0].plot(np.degrees(attitude_angles[:, 0]), power, 
                        color='blue', linewidth=2)
        axes[0, 0].set_xlabel('Yaw [deg]', fontsize=10)
        axes[0, 0].set_ylabel('Power [W]', fontsize=10)
        axes[0, 0].set_title('Power vs Yaw', fontsize=11, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Power vs pitch
        axes[0, 1].plot(np.degrees(attitude_angles[:, 1]), power,
                        color='green', linewidth=2)
        axes[0, 1].set_xlabel('Pitch [deg]', fontsize=10)
        axes[0, 1].set_ylabel('Power [W]', fontsize=10)
        axes[0, 1].set_title('Power vs Pitch', fontsize=11, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Power vs roll
        axes[1, 0].plot(np.degrees(attitude_angles[:, 2]), power,
                        color='red', linewidth=2)
        axes[1, 0].set_xlabel('Roll [deg]', fontsize=10)
        axes[1, 0].set_ylabel('Power [W]', fontsize=10)
        axes[1, 0].set_title('Power vs Roll', fontsize=11, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 3D scatter
        ax = fig.add_subplot(2, 2, 4, projection='3d')
        scatter = ax.scatter(np.degrees(attitude_angles[:, 0]),
                           np.degrees(attitude_angles[:, 1]),
                           np.degrees(attitude_angles[:, 2]),
                           c=power, cmap='viridis', s=20)
        ax.set_xlabel('Yaw [deg]', fontsize=10)
        ax.set_ylabel('Pitch [deg]', fontsize=10)
        ax.set_zlabel('Roll [deg]', fontsize=10)
        ax.set_title('Power vs Attitude (3D)', fontsize=11, fontweight='bold')
        plt.colorbar(scatter, ax=ax, label='Power [W]', shrink=0.8)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved attitude dependence to {save_path}")
    
    def create_deployment_animation(
        self,
        times: np.ndarray,
        wing_configs: Dict[str, np.ndarray],
        save_path: str = 'deployment_animation.gif',
        fps: int = 10,
        skip_frames: int = 5
    ):
        """
        Create animation of solar wing deployment
        
        Args:
            times: Time array [s]
            wing_configs: Dictionary of wing configurations over time
            save_path: Path to save animation
            fps: Frames per second
            skip_frames: Number of frames to skip for faster rendering
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        frames = range(0, len(times), skip_frames)
        
        def update(frame_idx):
            ax.clear()
            
            # Draw satellite body
            body_rect = plt.Rectangle((-1, -0.5), 2, 1, 
                                     fill=True, color='gray', alpha=0.7,
                                     label='Satellite body')
            ax.add_patch(body_rect)
            
            # Draw wings at current frame
            for wing_name, angles in wing_configs.items():
                angle = angles[frame_idx]
                wing_length = 2.0
                
                # Calculate wing position
                if 'left' in wing_name:
                    x_start = -1
                    direction = -1
                else:
                    x_start = 1
                    direction = 1
                
                x_end = x_start + direction * wing_length * np.cos(angle)
                y_end = wing_length * np.sin(angle)
                
                # Draw wing
                ax.plot([x_start, x_end], [0, y_end], 
                       linewidth=4, color='blue', label=wing_name)
                
                # Draw solar cells along wing
                num_cells = 5
                for i in range(num_cells):
                    t = (i + 0.5) / num_cells
                    x_cell = x_start + direction * wing_length * t * np.cos(angle)
                    y_cell = wing_length * t * np.sin(angle)
                    ax.scatter(x_cell, y_cell, s=50, color='orange', zorder=5)
            
            ax.set_xlim(-5, 5)
            ax.set_ylim(-3, 3)
            ax.set_aspect('equal')
            ax.set_xlabel('X [m]', fontsize=11)
            ax.set_ylabel('Y [m]', fontsize=11)
            ax.set_title(f'Deployment Animation: t = {times[frame_idx]:.1f} s',
                        fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='upper right')
        
        anim = FuncAnimation(fig, update, frames=frames, interval=1000//fps)
        
        # Save animation
        anim.save(save_path, writer='pillow', fps=fps)
        plt.close()
        
        print(f"Saved deployment animation to {save_path}")
    
    def plot_mass_breakdown(
        self,
        masses: Dict[str, float],
        save_path: str = 'mass_breakdown.png'
    ):
        """
        Plot spacecraft mass breakdown
        
        Args:
            masses: Dictionary of component masses {component: mass [kg]}
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Pie chart
        labels = list(masses.keys())
        sizes = list(masses.values())
        colors = self.colors[:len(labels)]
        
        axes[0].pie(sizes, labels=labels, autopct='%1.1f%%',
                   colors=colors, startangle=90)
        axes[0].set_title('Mass Distribution', fontsize=12, fontweight='bold')
        
        # Bar chart
        axes[1].bar(range(len(labels)), sizes, color=colors)
        axes[1].set_xticks(range(len(labels)))
        axes[1].set_xticklabels(labels, rotation=45, ha='right')
        axes[1].set_ylabel('Mass [kg]', fontsize=11)
        axes[1].set_title('Component Masses', fontsize=12, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        # Add total mass text
        total_mass = sum(sizes)
        axes[1].text(0.98, 0.98, f'Total: {total_mass:.1f} kg',
                    transform=axes[1].transAxes,
                    fontsize=12, fontweight='bold',
                    ha='right', va='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved mass breakdown to {save_path}")
    
    def plot_mission_timeline(
        self,
        phases: List[Dict],
        save_path: str = 'mission_timeline.png'
    ):
        """
        Plot mission timeline with phases
        
        Args:
            phases: List of phase dictionaries with 'name', 'start_time', 'duration'
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=(12, 5))
        
        y_positions = np.arange(len(phases))
        
        for i, phase in enumerate(phases):
            name = phase.get('name', f'Phase {i+1}')
            start = phase.get('start_time', 0)
            duration = phase.get('duration', 0)
            
            # Draw phase bar
            ax.barh(y_positions[i], duration, left=start, 
                   height=0.6, color=self.colors[i % len(self.colors)],
                   alpha=0.7, edgecolor='black', linewidth=1.5)
            
            # Add phase label
            ax.text(start + duration/2, y_positions[i], name,
                   ha='center', va='center', fontsize=10, fontweight='bold')
            
            # Add duration text
            ax.text(start + duration + 0.5, y_positions[i], f'{duration}s',
                   ha='left', va='center', fontsize=9)
        
        ax.set_yticks(y_positions)
        ax.set_yticklabels([])
        ax.set_xlabel('Time [s]', fontsize=11)
        ax.set_title('Mission Timeline', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved mission timeline to {save_path}")
    
    def plot_controller_performance(
        self,
        times: np.ndarray,
        reference: np.ndarray,
        actual: np.ndarray,
        control_signal: Optional[np.ndarray] = None,
        error: Optional[np.ndarray] = None,
        save_path: str = 'controller_performance.png'
    ):
        """
        Plot controller performance analysis
        
        Args:
            times: Time array [s]
            reference: Reference signal
            actual: Actual output
            control_signal: Control signal (optional)
            error: Tracking error (optional)
            save_path: Path to save figure
        """
        num_plots = 1
        if control_signal is not None:
            num_plots += 1
        if error is not None:
            num_plots += 1
            
        fig, axes = plt.subplots(num_plots, 1, figsize=(12, 3 * num_plots))
        if num_plots == 1:
            axes = [axes]
        
        plot_idx = 0
        
        # Tracking
        axes[plot_idx].plot(times, reference, 'r--', linewidth=2, label='Reference')
        axes[plot_idx].plot(times, actual, 'b-', linewidth=2, label='Actual')
        axes[plot_idx].fill_between(times, reference, actual, alpha=0.2, color='orange')
        axes[plot_idx].set_ylabel('Value', fontsize=11)
        axes[plot_idx].set_title('Controller Tracking Performance', fontsize=12, fontweight='bold')
        axes[plot_idx].grid(True, alpha=0.3)
        axes[plot_idx].legend(loc='best')
        plot_idx += 1
        
        # Control signal
        if control_signal is not None:
            axes[plot_idx].plot(times, control_signal, 'g-', linewidth=1.5, label='Control')
            axes[plot_idx].set_ylabel('Control Signal', fontsize=11)
            axes[plot_idx].grid(True, alpha=0.3)
            axes[plot_idx].legend(loc='best')
            plot_idx += 1
        
        # Error
        if error is not None:
            axes[plot_idx].plot(times, error, 'm-', linewidth=1.5, label='Error')
            axes[plot_idx].axhline(0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
            axes[plot_idx].fill_between(times, 0, error, where=(error>0), 
                                      color='green', alpha=0.2, label='Positive error')
            axes[plot_idx].fill_between(times, 0, error, where=(error<0), 
                                      color='red', alpha=0.2, label='Negative error')
            axes[plot_idx].set_ylabel('Error', fontsize=11)
            axes[plot_idx].set_xlabel('Time [s]', fontsize=11)
            axes[plot_idx].grid(True, alpha=0.3)
            axes[plot_idx].legend(loc='best')
        elif plot_idx < len(axes):
            axes[plot_idx].set_xlabel('Time [s]', fontsize=11)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved controller performance to {save_path}")
    
    def create_summary_dashboard(
        self,
        times: np.ndarray,
        wing_angles: Dict[str, np.ndarray],
        power: np.ndarray,
        attitude: Optional[np.ndarray] = None,
        save_path: str = 'summary_dashboard.png'
    ):
        """
        Create a comprehensive summary dashboard
        
        Args:
            times: Time array [s]
            wing_angles: Dictionary of wing angles
            power: Power generation array
            attitude: Attitude angles [rad] (optional)
            save_path: Path to save figure
        """
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # Main deployment plot
        ax1 = fig.add_subplot(gs[0, :2])
        for i, (wing_name, angles) in enumerate(wing_angles.items()):
            ax1.plot(times, np.degrees(angles), 
                    label=wing_name, color=self.colors[i % len(self.colors)],
                    linewidth=2)
        ax1.set_ylabel('Deployment Angle [deg]', fontsize=11)
        ax1.set_title('Deployment Progress', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='best')
        
        # Power plot
        ax2 = fig.add_subplot(gs[1, :2])
        ax2.plot(times, power, color='green', linewidth=2)
        ax2.fill_between(times, 0, power, color='green', alpha=0.2)
        ax2.set_ylabel('Power [W]', fontsize=11)
        ax2.set_title('Power Generation', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Deployment rate
        ax3 = fig.add_subplot(gs[2, :2])
        for i, (wing_name, angles) in enumerate(wing_angles.items()):
            if len(angles) > 1:
                rate = np.degrees(np.diff(angles)) / (times[1] - times[0])
                ax3.plot(times[1:], rate, label=f'{wing_name} rate',
                        color=self.colors[i % len(self.colors)], linestyle='--')
        ax3.set_ylabel('Deployment Rate [deg/s]', fontsize=11)
        ax3.set_xlabel('Time [s]', fontsize=11)
        ax3.set_title('Deployment Rate', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.legend(loc='best')
        
        # Statistics panel
        ax4 = fig.add_subplot(gs[:, 2])
        ax4.axis('off')
        
        stats_text = "MISSION STATISTICS\n"
        stats_text += "=" * 30 + "\n\n"
        stats_text += f"Duration: {times[-1]:.1f} s\n"
        stats_text += f"Max Power: {np.max(power):.1f} W\n"
        stats_text += f"Avg Power: {np.mean(power):.1f} W\n"
        stats_text += f"Total Energy: {np.sum(power) * (times[1] - times[0]) / 3600:.2f} Wh\n\n"
        
        for wing_name, angles in wing_angles.items():
            final_angle = np.degrees(angles[-1])
            stats_text += f"{wing_name.title()} Wing:\n"
            stats_text += f"  Final: {final_angle:.1f} deg\n"
            stats_text += f"  Progress: {final_angle/180*100:.1f}%\n\n"
        
        ax4.text(0.1, 0.95, stats_text, transform=ax4.transAxes,
                fontsize=11, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.suptitle('Mission Summary Dashboard', fontsize=14, fontweight='bold')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved summary dashboard to {save_path}")


def plot_solar_panel_efficiency(
    sun_angles: np.ndarray,
    efficiency_curve: np.ndarray,
    save_path: str = 'solar_efficiency.png'
):
    """
    Plot solar panel efficiency vs sun incidence angle
    
    Args:
        sun_angles: Sun incidence angles [deg]
        efficiency_curve: Normalized efficiency (0-1)
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(sun_angles, efficiency_curve * 100, 'b-', linewidth=2.5)
    ax.fill_between(sun_angles, 0, efficiency_curve * 100, alpha=0.3, color='blue')
    
    # Mark 80% efficiency region
    ax.axhline(80, color='red', linestyle='--', linewidth=1.5, label='80% threshold')
    ax.axvspan(-30, 30, alpha=0.2, color='green', label='Optimal range')
    
    ax.set_xlabel('Sun Incidence Angle [deg]', fontsize=11)
    ax.set_ylabel('Relative Efficiency [%]', fontsize=11)
    ax.set_title('Solar Panel Efficiency vs Sun Angle', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    ax.set_ylim(0, 105)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
