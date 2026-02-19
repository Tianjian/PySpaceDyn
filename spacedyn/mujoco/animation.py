"""
MuJoCo 3D Animation and Visualization Module

Provides real-time 3D animation capabilities for space robot simulations,
including solar deployment, manipulator operation, and mission scenarios.
"""

import numpy as np
import mujoco
from typing import Optional, Dict, List, Tuple, Callable
import time


class MuJoCoAnimator:
    """
    Real-time 3D animator for MuJoCo simulations.

    Features:
    - Real-time 3D visualization
    - Trajectory visualization
    - Power level indicator
    - Mission phase overlay
    - Recording capability
    - Interactive restart button
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        fps: int = 30,
        record: bool = False,
        record_path: Optional[str] = None,
        initial_state_callback: Optional[Callable] = None
    ):
        """
        Initialize the animator.

        Args:
            model: MuJoCo model
            data: MuJoCo data
            fps: Target frames per second
            record: Whether to record video
            record_path: Path to save video (.mp4)
            initial_state_callback: Function to restore initial state (for restart)
        """
        self.model = model
        self.data = data
        self.fps = fps
        self.record = record
        self.record_path = record_path
        self.dt = 1.0 / fps
        self.viewer = None
        self.trajectory_points = []
        self.max_trajectory_points = 500
        self.power_level = 0.0
        self.mission_phase = "Unknown"
        self.overlays = {}
        self.initial_state_callback = initial_state_callback
        self.should_restart = False
        self._store_initial_state()
        
    def launch_viewer(self) -> bool:
        """
        Launch the MuJoCo 3D viewer with interactive controls.

        Returns:
            True if viewer launched successfully
        """
        try:
            from mujoco import viewer
            # Use launch_passive for compatibility
            self.viewer = viewer.launch_passive(self.model, self.data)
            print("3D Viewer launched successfully")
            print("Controls:")
            print("  - Mouse drag: Rotate camera")
            print("  - Scroll: Zoom")
            print("  - Shift+drag: Pan")
            print("  - Space: Pause")
            print("  - Tab: Cycle views")
            print("  - 'R' key: Restart simulation to initial folded state")
            print("\nNote: Reference frame (X=red, Y=green, Z=blue) and grid are in the scene")
            return True
        except ImportError:
            print("MuJoCo viewer not available")
            print("Install with: pip install mujoco-python-viewer")
            return False
        except Exception as e:
            print(f"Failed to launch viewer: {e}")
            return False
    
    def _store_initial_state(self):
        """Store initial state for restart functionality."""
        self.initial_qpos = self.data.qpos.copy()
        self.initial_qvel = self.data.qvel.copy()
        self.initial_time = self.data.time

    def update_overlays(self, **kwargs):
        """Update overlay information."""
        self.overlays.update(kwargs)

    def reset_to_initial_state(self):
        """Reset simulation to initial state."""
        if self.initial_state_callback is not None:
            # Use custom callback if provided
            self.initial_state_callback()
        else:
            # Use stored initial state
            self.data.qpos[:] = self.initial_qpos[:]
            self.data.qvel[:] = self.initial_qvel[:]
            self.data.time = self.initial_time

            # Update forward kinematics
            mujoco.mj_forward(self.model, self.data)

        print("Simulation reset to initial state")
        self.should_restart = False
    
    def add_trajectory_point(self, position: np.ndarray):
        """
        Add a point to the trajectory visualization.
        
        Args:
            position: 3D position [x, y, z]
        """
        self.trajectory_points.append(position.copy())
        if len(self.trajectory_points) > self.max_trajectory_points:
            self.trajectory_points.pop(0)
    
    def clear_trajectory(self):
        """Clear the trajectory."""
        self.trajectory_points = []
    
    def render_frame(self):
        """Render a single frame."""
        if self.viewer is not None:
            self.viewer.sync()
    
    def step_animation(
        self,
        control: Optional[np.ndarray] = None,
        num_steps: int = 1,
        sleep_time: Optional[float] = None
    ):
        """
        Step the simulation and render.
        
        Args:
            control: Control input (if any)
            num_steps: Number of physics steps per frame
            sleep_time: Time to sleep after rendering (None = auto)
        """
        # Step physics
        for _ in range(num_steps):
            if control is not None:
                self.data.ctrl[:] = control
            mujoco.mj_step(self.model, self.data)
        
        # Render
        self.render_frame()
        
        # Sleep for real-time playback
        if sleep_time is None:
            sleep_time = self.dt
        if sleep_time > 0:
            time.sleep(sleep_time)
    
    def animate_sequence(
        self,
        duration: float,
        control_callback: Optional[Callable] = None,
        record: bool = None,
        enable_restart: bool = True
    ):
        """
        Animate a sequence of frames.

        Args:
            duration: Animation duration in seconds
            control_callback: Callback function for control input
            record: Whether to record (overrides init)
            enable_restart: Whether to enable 'R' key to restart
        """
        num_frames = int(duration * self.fps)
        record = record if record is not None else self.record

        print(f"Animating {num_frames} frames at {self.fps} FPS...")
        if enable_restart:
            print("Press 'R' during animation to restart to initial state")

        # Store original qpos for restart
        original_qpos = self.data.qpos.copy()
        original_qvel = self.data.qvel.copy()
        original_time = self.data.time

        for i in range(num_frames):
            # Check for restart request
            if self.should_restart and enable_restart:
                self._restore_state(original_qpos, original_qvel, original_time)
                i = -1  # Reset loop counter
                continue

            # Get control from callback
            control = None
            if control_callback is not None:
                control = control_callback(self.data, i / num_frames)

            # Step and render
            self.step_animation(control)

            # Record frame if enabled
            if record and self.record_path:
                # TODO: Implement frame recording
                pass

        print(f"Animation complete: {num_frames} frames")

    def _restore_state(self, qpos, qvel, time):
        """Restore simulation state."""
        self.data.qpos[:] = qpos[:]
        self.data.qvel[:] = qvel[:]
        self.data.time = time
        mujoco.mj_forward(self.model, self.data)
        print("Simulation restarted to initial state")
        self.should_restart = False
    
    def close(self):
        """Close the viewer."""
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None


class SolarDeploymentAnimator(MuJoCoAnimator):
    """
    Specialized animator for solar array deployment.
    """
    
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        wing_indices: Dict[str, List[int]],
        fps: int = 30
    ):
        """
        Initialize solar deployment animator.
        
        Args:
            model: MuJoCo model
            data: MuJoCo data
            wing_indices: Dictionary mapping 'left'/'right' to joint indices
            fps: Frames per second
        """
        super().__init__(model, data, fps)
        self.wing_indices = wing_indices
        self.deployment_progress = 0.0
        self.target_angles = {'left': 0.0, 'right': 0.0}
    
    def animate_deployment(
        self,
        duration: float,
        left_target: float = np.pi,
        right_target: float = np.pi,
        sequential: bool = True,
        delay: float = 2.0
    ):
        """
        Animate solar array deployment.
        
        Args:
            duration: Deployment duration [s]
            left_target: Left wing target angle [rad]
            right_target: Right wing target angle [rad]
            sequential: Deploy wings sequentially (left first)
            delay: Delay between sequential deployments [s]
        """
        self.target_angles = {'left': left_target, 'right': right_target}
        num_frames = int(duration * self.fps)
        
        print(f"\nAnimating solar deployment:")
        print(f"  Duration: {duration}s")
        print(f"  Left target: {np.degrees(left_target):.1f}°")
        print(f"  Right target: {np.degrees(right_target):.1f}°")
        print(f"  Sequential: {sequential}")
        
        if sequential:
            self._animate_sequential_deployment(
                num_frames, left_target, right_target, delay
            )
        else:
            self._animate_simultaneous_deployment(
                num_frames, left_target, right_target
            )
        
        print("Deployment animation complete!")
    
    def _animate_sequential_deployment(
        self,
        num_frames: int,
        left_target: float,
        right_target: float,
        delay: float
    ):
        """Animate sequential wing deployment."""
        delay_frames = int(delay * self.fps)
        left_frames = num_frames // 2
        right_frames = num_frames - left_frames - delay_frames
        
        # Deploy left wing
        print(f"  Deploying left wing...")
        for i in range(left_frames):
            progress = i / left_frames
            angle = self._smooth_step(progress) * left_target
            
            for j in self.wing_indices['left']:
                self.data.qpos[j] = angle
            
            self.deployment_progress = progress * 0.5
            self.step_animation()
        
        # Delay
        print(f"  Waiting {delay}s...")
        for i in range(delay_frames):
            self.step_animation()
        
        # Deploy right wing
        print(f"  Deploying right wing...")
        for i in range(right_frames):
            progress = i / right_frames
            angle = self._smooth_step(progress) * right_target
            
            for j in self.wing_indices['right']:
                self.data.qpos[j] = angle
            
            self.deployment_progress = 0.5 + progress * 0.5
            self.step_animation()
    
    def _animate_simultaneous_deployment(
        self,
        num_frames: int,
        left_target: float,
        right_target: float
    ):
        """Animate simultaneous wing deployment."""
        print(f"  Deploying both wings simultaneously...")
        
        for i in range(num_frames):
            progress = i / num_frames
            smooth_progress = self._smooth_step(progress)
            
            left_angle = smooth_progress * left_target
            right_angle = smooth_progress * right_target
            
            for j in self.wing_indices['left']:
                self.data.qpos[j] = left_angle
            for j in self.wing_indices['right']:
                self.data.qpos[j] = right_angle
            
            self.deployment_progress = progress
            self.step_animation()
    
    @staticmethod
    def _smooth_step(t: float) -> float:
        """Smooth S-curve interpolation."""
        return t * t * (3 - 2 * t)


class ManipulatorAnimator(MuJoCoAnimator):
    """
    Specialized animator for manipulator operations.
    """
    
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        joint_indices: List[int],
        gripper_indices: Optional[List[int]] = None,
        fps: int = 30
    ):
        """
        Initialize manipulator animator.
        
        Args:
            model: MuJoCo model
            data: MuJoCo data
            joint_indices: List of manipulator joint indices
            gripper_indices: List of gripper actuator indices
            fps: Frames per second
        """
        super().__init__(model, data, fps)
        self.joint_indices = joint_indices
        self.gripper_indices = gripper_indices or []
        self.current_target = np.zeros(len(joint_indices))
    
    def animate_trajectory(
        self,
        trajectory: np.ndarray,
        duration: float,
        gripper_values: Optional[np.ndarray] = None
    ):
        """
        Animate manipulator following a trajectory.
        
        Args:
            trajectory: Joint trajectory (T x num_joints)
            duration: Animation duration [s]
            gripper_values: Gripper actuation values (T x num_gripper)
        """
        num_frames = int(duration * self.fps)
        trajectory_frames = trajectory.shape[0]
        
        print(f"\nAnimating manipulator trajectory:")
        print(f"  Duration: {duration}s")
        print(f"  Trajectory points: {trajectory_frames}")
        
        for i in range(num_frames):
            # Interpolate trajectory
            t = i / num_frames
            traj_idx = int(t * (trajectory_frames - 1))
            
            # Set joint positions
            for j, joint_idx in enumerate(self.joint_indices):
                self.data.qpos[joint_idx] = trajectory[traj_idx, j]
            
            # Set gripper
            if gripper_values is not None:
                for j, grip_idx in enumerate(self.gripper_indices):
                    self.data.ctrl[grip_idx] = gripper_values[traj_idx, j]
            
            self.step_animation()
        
        print("Trajectory animation complete!")
    
    def animate_circular_motion(
        self,
        center: np.ndarray,
        radius: float,
        axis: int = 2,
        duration: float = 5.0,
        revolutions: float = 1.0
    ):
        """
        Animate manipulator tip in circular motion.
        
        Args:
            center: Center position [x, y, z]
            radius: Circle radius [m]
            axis: Rotation axis (0=x, 1=y, 2=z)
            duration: Animation duration [s]
            revolutions: Number of rotations
        """
        num_frames = int(duration * self.fps)
        
        print(f"\nAnimating circular motion:")
        print(f"  Center: {center}")
        print(f"  Radius: {radius:.3f} m")
        print(f"  Revolutions: {revolutions}")
        
        for i in range(num_frames):
            t = i / num_frames
            angle = 2 * np.pi * revolutions * t
            
            # Calculate circular position
            if axis == 0:
                position = center + radius * np.array([
                    0,
                    np.cos(angle),
                    np.sin(angle)
                ])
            elif axis == 1:
                position = center + radius * np.array([
                    np.cos(angle),
                    0,
                    np.sin(angle)
                ])
            else:
                position = center + radius * np.array([
                    np.cos(angle),
                    np.sin(angle),
                    0
                ])
            
            # Update target (simplified - would need IK for real systems)
            for j in range(len(self.joint_indices)):
                # Simple harmonic motion as placeholder
                self.data.qpos[self.joint_indices[j]] = 0.1 * np.sin(angle + j * np.pi / 4)
            
            self.add_trajectory_point(position)
            self.step_animation()
        
        print("Circular motion complete!")


class MissionAnimator(MuJoCoAnimator):
    """
    Complete mission animator with phase management.
    """
    
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        fps: int = 30,
        record: bool = False
    ):
        """
        Initialize mission animator.
        
        Args:
            model: MuJoCo model
            data: MuJoCo data
            fps: Frames per second
            record: Whether to record
        """
        super().__init__(model, data, fps, record)
        self.current_phase = 0
        self.phases = []
        self.phase_start_times = []
    
    def add_phase(
        self,
        name: str,
        duration: float,
        action: Optional[Callable] = None
    ):
        """
        Add a mission phase.
        
        Args:
            name: Phase name
            duration: Phase duration [s]
            action: Action callback (optional)
        """
        start_time = sum(p['duration'] for p in self.phases)
        self.phases.append({
            'name': name,
            'start_time': start_time,
            'duration': duration,
            'action': action
        })
    
    def animate_mission(
        self,
        control_callback: Optional[Callable] = None,
        telemetry_callback: Optional[Callable] = None
    ):
        """
        Animate the complete mission.
        
        Args:
            control_callback: Control input callback
            telemetry_callback: Telemetry logging callback
        """
        total_duration = sum(p['duration'] for p in self.phases)
        num_frames = int(total_duration * self.fps)
        
        print(f"\n{'='*60}")
        print(f"Starting Mission Animation")
        print(f"{'='*60}")
        print(f"Total duration: {total_duration:.1f}s")
        print(f"Phases: {len(self.phases)}")
        print(f"\nPhase sequence:")
        for i, phase in enumerate(self.phases):
            print(f"  {i+1}. {phase['name']} ({phase['duration']}s)")
        print()
        
        for i in range(num_frames):
            current_time = i / self.fps
            
            # Determine current phase
            phase_idx = -1
            for idx, phase in enumerate(self.phases):
                if phase['start_time'] <= current_time < phase['start_time'] + phase['duration']:
                    phase_idx = idx
                    break
            
            if phase_idx >= 0:
                phase = self.phases[phase_idx]
                
                # Update phase info
                if phase_idx != self.current_phase:
                    self.current_phase = phase_idx
                    self.mission_phase = phase['name']
                    print(f"Entering phase: {phase['name']}")
                
                # Execute phase action
                if phase['action'] is not None:
                    phase['action'](self.data, current_time, i, num_frames)
            
            # Get control
            control = None
            if control_callback is not None:
                control = control_callback(self.data, current_time, self.current_phase)
            
            # Log telemetry
            if telemetry_callback is not None:
                telemetry_callback(self.data, current_time, self.current_phase)
            
            # Step and render
            self.step_animation(control)
        
        print(f"\n{'='*60}")
        print(f"Mission Animation Complete!")
        print(f"{'='*60}")


def create_spacecraft_animator(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    fps: int = 30,
    mode: str = "mission",
    interactive: bool = True,
    initial_state_callback: Optional[Callable] = None
) -> MuJoCoAnimator:
    """
    Factory function to create appropriate animator.

    Args:
        model: MuJoCo model
        data: MuJoCo data
        fps: Frames per second
        mode: Animation mode ('basic', 'solar', 'manipulator', 'mission')
        interactive: Whether to use interactive viewer with keyboard support
        initial_state_callback: Function to restore initial state for restart

    Returns:
        Appropriate animator instance
    """
    # Choose animator class based on mode and interactive flag
    if interactive:
        # Use interactive animator with restart support
        base_animator = InteractiveAnimator(model, data, fps, initial_state_callback)
    else:
        # Use basic animator
        base_animator = MuJoCoAnimator(model, data, fps, initial_state_callback=initial_state_callback)

    if mode == "solar":
        # Identify wing joints
        wing_indices = {'left': [], 'right': []}
        for i in range(model.njnt):
            joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
            if 'left' in joint_name.lower() and 'wing' in joint_name.lower():
                wing_indices['left'].append(i)
            elif 'right' in joint_name.lower() and 'wing' in joint_name.lower():
                wing_indices['right'].append(i)

        animator = SolarDeploymentAnimator(model, data, wing_indices, fps)
        # Copy interactive features
        animator.initial_state_callback = initial_state_callback
        animator._store_initial_state()
        return animator

    elif mode == "manipulator":
        # Identify manipulator joints
        joint_indices = []
        for i in range(model.njnt):
            joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
            if 'arm' in joint_name.lower() or 'manipulator' in joint_name.lower():
                joint_indices.append(i)

        return ManipulatorAnimator(model, data, joint_indices, fps)

    elif mode == "mission":
        animator = MissionAnimator(model, data, fps)
        animator.initial_state_callback = initial_state_callback
        animator._store_initial_state()
        return animator

    else:
        return base_animator


class InteractiveAnimator(MuJoCoAnimator):
    """
    Interactive animator with keyboard controls for restart functionality.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        fps: int = 30,
        initial_state_callback: Optional[Callable] = None
    ):
        """Initialize interactive animator."""
        super().__init__(model, data, fps, initial_state_callback=initial_state_callback)
        self.restart_pressed = False

    def launch_viewer(self) -> bool:
        """
        Launch MuJoCo viewer with keyboard input support.

        Returns:
            True if viewer launched successfully
        """
        try:
            # Try to use glfw-based viewer for keyboard support
            try:
                import glfw
                return self._launch_glfw_viewer()
            except ImportError:
                print("GLFW not available, falling back to basic viewer")
                return super().launch_viewer()
        except Exception as e:
            print(f"Failed to launch interactive viewer: {e}")
            return super().launch_viewer()

    def _launch_glfw_viewer(self) -> bool:
        """Launch GLFW-based viewer with keyboard support."""
        import glfw
        from mujoco import MjvCamera, MjvOption, mjrContext, mjr_render, glfw_make_context_current, glfw_get_window_size

        # Initialize GLFW
        if not glfw.init():
            print("Failed to initialize GLFW")
            return False

        # Create window
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        window = glfw.create_window(1200, 900, "PySpaceDyn - Press 'R' to restart", None, None)
        if not window:
            glfw.terminate()
            return False

        glfw.make_context_current(window)
        glfw.swap_interval(1)

        # Initialize MuJoCo rendering
        ctx = mjrContext()
        camera = MjvCamera()
        opt = MjvOption()

        # Set camera
        mujoco.mjv_defaultCamera(camera)
        mujoco.mjv_defaultOption(opt)

        # Make window visible
        glfw.show_window(window)

        self.viewer_window = window
        print("Interactive viewer launched")
        print("Press 'R' to restart to initial folded state")
        return True

    def animate_sequence(
        self,
        duration: float,
        control_callback: Optional[Callable] = None,
        record: bool = None,
        enable_restart: bool = True
    ):
        """
        Animate with interactive restart support.

        Args:
            duration: Animation duration in seconds
            control_callback: Callback function for control input
            record: Whether to record
            enable_restart: Whether to enable 'R' key to restart
        """
        num_frames = int(duration * self.fps)

        # Store initial state
        initial_qpos = self.data.qpos.copy()
        initial_qvel = self.data.qvel.copy()
        initial_time = self.data.time

        # Check if we have an interactive viewer
        if not hasattr(self, 'viewer_window'):
            # Use parent implementation
            return super().animate_sequence(duration, control_callback, record, enable_restart)

        import glfw
        window = self.viewer_window

        print(f"Animating {num_frames} frames at {self.fps} FPS...")
        print("Press 'R' to restart simulation to initial folded state")

        for i in range(num_frames):
            # Check for window close
            if glfw.window_should_close(window):
                break

            # Check for 'R' key press
            self.restart_pressed = False
            glfw.poll_events()

            # Get key states
            state = glfw.get_key(window, glfw.KEY_R)
            if state == glfw.PRESS:
                if not self.restart_pressed:
                    self.restart_pressed = True
                    self._restore_state(initial_qpos, initial_qvel, initial_time)
                    i = -1  # Reset loop counter
                    continue

            # Get control from callback
            control = None
            if control_callback is not None:
                control = control_callback(self.data, i / num_frames)

            # Step physics
            for _ in range(1):
                if control is not None:
                    self.data.ctrl[:] = control
                mujoco.mj_step(self.model, self.data)

            # Render
            mujoco.mj_forward(self.model, self.data)

            # Update window
            glfw.swap_buffers(window)

            # Sleep for real-time
            time.sleep(self.dt)

        print(f"Animation complete: {num_frames} frames")
