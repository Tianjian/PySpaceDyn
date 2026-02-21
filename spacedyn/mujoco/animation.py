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
            # Use launch_passive for programmatic control
            self.viewer = viewer.launch_passive(self.model, self.data)

            # Set initial camera position to be further away for better overview
            # Adjust camera to avoid back-lighting
            self.viewer.cam.azimuth = -45  # Looking from side-front
            self.viewer.cam.elevation = 20    # Slightly elevated view
            self.viewer.cam.distance = 3.5     # Increased distance for wider view

            print("3D Viewer launched successfully")
            print("Controls:")
            print("  - Mouse drag: Rotate camera")
            print("  - Scroll: Zoom")
            print("  - Shift+drag: Pan")
            print("  - Space: Pause")
            print("  - Tab: Cycle views")
            print("\nNote: Click the viewer window to give it keyboard focus")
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
        enable_restart: bool = True,
        check_stdin: bool = True
    ):
        """
        Animate a sequence of frames.

        Args:
            duration: Animation duration in seconds
            control_callback: Callback function for control input
            record: Whether to record (overrides init)
            enable_restart: Whether to enable restart functionality
            check_stdin: Whether to check stdin for restart command
        """
        import sys
        import select

        num_frames = int(duration * self.fps)
        record = record if record is not None else self.record

        print(f"Animating {num_frames} frames at {self.fps} FPS...")
        if enable_restart and check_stdin:
            print("Type 'r' or 'restart' in the terminal to restart to initial state")
            print("Type 'q' or 'quit' to stop early")

        # Store original qpos for restart
        original_qpos = self.data.qpos.copy()
        original_qvel = self.data.qvel.copy()
        original_time = self.data.time

        try:
            for i in range(num_frames):
                # Check stdin for commands
                if enable_restart and check_stdin:
                    if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                        cmd = sys.stdin.readline().strip().lower()
                        if cmd in ['r', 'restart']:
                            print("\n*** Restarting simulation to initial state ***")
                            self._restore_state(original_qpos, original_qvel, original_time)
                            i = -1  # Reset loop counter
                            continue
                        elif cmd in ['q', 'quit']:
                            print("\n*** Animation stopped by user ***")
                            break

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

        except KeyboardInterrupt:
            print("\n*** Animation interrupted by Ctrl+C ***")

        print(f"Animation complete: {i+1} frames")

    def _restore_state(self, qpos, qvel, time):
        """Restore simulation state."""
        self.data.qpos[:] = qpos[:]
        self.data.qvel[:] = qvel[:]
        self.data.time = time
        mujoco.mj_forward(self.model, self.data)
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

        # Apply high damping after deployment to prevent backlash
        self._apply_lock_damping()

        print("Deployment animation complete!")
    
    def _animate_sequential_deployment(
        self,
        num_frames: int,
        left_target: float,
        right_target: float,
        delay: float
    ):
        """Animate sequential wing deployment with far-end-first unfolding."""
        import sys
        import select

        delay_frames = int(delay * self.fps)
        left_frames = num_frames // 2
        right_frames = num_frames - left_frames - delay_frames

        # Deploy left wing
        print(f"  Deploying left wing...")
        for i in range(left_frames):
            # Check stdin for restart command
            if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                cmd = sys.stdin.readline().strip().lower()
                if cmd in ['r', 'restart']:
                    print("\n*** Restarting deployment to folded state ***")
                    self.reset_to_initial_state()
                    # Restart from beginning
                    i = -1
                    continue
                elif cmd in ['q', 'quit']:
                    print("\n*** Deployment stopped by user ***")
                    return

            progress = i / left_frames

            # Set joint positions with far-end-first strategy
            for j in self.wing_indices['left']:
                qpos_idx = self.model.jnt_qposadr[j]
                joint_name = self.model.names[self.model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')

                if 'deployment' in joint_name.lower():
                    # Deployment joint: 0° → target_angle
                    # Deployment joint unfolds LAST (slowest)
                    # 2x speed - clamp to [0, 1] to avoid reverse motion
                    deploy_progress = self._smooth_step(min(1.0, progress * 2.0))
                    self.data.qpos[qpos_idx] = deploy_progress * left_target
                elif 'hinge' in joint_name.lower():
                    # Extract hinge number to determine speed and start delay
                    hinge_idx = self._extract_hinge_index(joint_name)
                    if hinge_idx >= 0:
                        # Far-end hinges start FIRST with HIGHER speed
                        # 2x speed - expanded for 8 panels (7 hinges)
                        # Linear gradient: near-end hinges delay more, far-end hinges start earlier
                        # hinge0_1 (index 0): start_delay=54%, speed=1.0x (slowest, near body)
                        # hinge1_2 (index 1): start_delay=45%, speed=1.5x
                        # hinge2_3 (index 2): start_delay=36%, speed=2.0x
                        # hinge3_4 (index 3): start_delay=27%, speed=2.5x
                        # hinge4_5 (index 4): start_delay=18%, speed=3.0x
                        # hinge5_6 (index 5): start_delay=9%,  speed=3.5x
                        # hinge6_7 (index 6): start_delay=0%,  speed=4.0x (fastest, far from body)
                        start_delays = [0.54, 0.45, 0.36, 0.27, 0.18, 0.09, 0.0]
                        speed_factors = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
                        if hinge_idx < len(start_delays):
                            start_delay = start_delays[hinge_idx]
                            speed_factor = speed_factors[hinge_idx]
                        else:
                            # Fallback for unexpected hinge indices
                            start_delay = 0.0
                            speed_factor = 4.0

                        if progress > start_delay:
                            effective_progress = (progress - start_delay) / (1.0 - start_delay)
                            hinge_progress = min(1.0, effective_progress * speed_factor)
                        else:
                            hinge_progress = 0.0  # Not started yet

                        joint_idx = j
                        if self.model.jnt_limited[joint_idx]:
                            jnt_range = self.model.jnt_range[joint_idx]
                            max_val = jnt_range[1]
                            if max_val > 0:
                                self.data.qpos[qpos_idx] = (1 - self._smooth_step(hinge_progress)) * np.pi
                            else:
                                self.data.qpos[qpos_idx] = (1 - self._smooth_step(hinge_progress)) * (-np.pi)

            mujoco.mj_forward(self.model, self.data)
            self.deployment_progress = progress * 0.5
            self.render_frame()
            time.sleep(self.dt)

        # Delay
        print(f"  Waiting {delay}s...")
        for i in range(delay_frames):
            # Check stdin for restart command
            if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                cmd = sys.stdin.readline().strip().lower()
                if cmd in ['r', 'restart']:
                    print("\n*** Restarting deployment to folded state ***")
                    self.reset_to_initial_state()
                    # Restart from beginning
                    return self._animate_sequential_deployment(num_frames, left_target, right_target, delay)
                elif cmd in ['q', 'quit']:
                    print("\n*** Deployment stopped by user ***")
                    return

            mujoco.mj_forward(self.model, self.data)
            self.render_frame()
            time.sleep(self.dt)

        # Deploy right wing
        print(f"  Deploying right wing...")
        for i in range(right_frames):
            # Check stdin for restart command
            if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                cmd = sys.stdin.readline().strip().lower()
                if cmd in ['r', 'restart']:
                    print("\n*** Restarting deployment to folded state ***")
                    self.reset_to_initial_state()
                    # Restart from beginning
                    return self._animate_sequential_deployment(num_frames, left_target, right_target, delay)
                elif cmd in ['q', 'quit']:
                    print("\n*** Deployment stopped by user ***")
                    return

            progress = i / right_frames

            # Set joint positions with far-end-first strategy
            for j in self.wing_indices['right']:
                qpos_idx = self.model.jnt_qposadr[j]
                joint_name = self.model.names[self.model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')

                if 'deployment' in joint_name.lower():
                    # Deployment joint unfolds LAST (slowest)
                    # 2x speed - clamp to [0, 1] to avoid reverse motion
                    deploy_progress = self._smooth_step(min(1.0, progress * 2.0))
                    self.data.qpos[qpos_idx] = deploy_progress * right_target
                elif 'hinge' in joint_name.lower():
                    hinge_idx = self._extract_hinge_index(joint_name)
                    if hinge_idx >= 0:
                        # 2x speed - expanded for 8 panels (7 hinges)
                        start_delays = [0.54, 0.45, 0.36, 0.27, 0.18, 0.09, 0.0]
                        speed_factors = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
                        if hinge_idx < len(start_delays):
                            start_delay = start_delays[hinge_idx]
                            speed_factor = speed_factors[hinge_idx]
                        else:
                            # Fallback for unexpected hinge indices
                            start_delay = 0.0
                            speed_factor = 4.0

                        if progress > start_delay:
                            effective_progress = (progress - start_delay) / (1.0 - start_delay)
                            hinge_progress = min(1.0, effective_progress * speed_factor)
                        else:
                            hinge_progress = 0.0

                        joint_idx = j
                        if self.model.jnt_limited[joint_idx]:
                            jnt_range = self.model.jnt_range[joint_idx]
                            max_val = jnt_range[1]
                            if max_val > 0:
                                self.data.qpos[qpos_idx] = (1 - self._smooth_step(hinge_progress)) * np.pi
                            else:
                                self.data.qpos[qpos_idx] = (1 - self._smooth_step(hinge_progress)) * (-np.pi)

            mujoco.mj_forward(self.model, self.data)
            self.deployment_progress = 0.5 + progress * 0.5
            self.render_frame()
            time.sleep(self.dt)
    
    def _animate_simultaneous_deployment(
        self,
        num_frames: int,
        left_target: float,
        right_target: float
    ):
        """Animate simultaneous wing deployment with far-end-first unfolding."""
        import sys
        import select

        print(f"  Deploying both wings simultaneously...")

        for i in range(num_frames):
            # Check stdin for restart command
            if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                cmd = sys.stdin.readline().strip().lower()
                if cmd in ['r', 'restart']:
                    print("\n*** Restarting deployment to folded state ***")
                    self.reset_to_initial_state()
                    # Restart from beginning
                    return self._animate_simultaneous_deployment(num_frames, left_target, right_target)
                elif cmd in ['q', 'quit']:
                    print("\n*** Deployment stopped by user ***")
                    return

            progress = i / num_frames

            # Deploy both wings with far-end-first strategy
            for wing_side, target in [('left', left_target), ('right', right_target)]:
                for j in self.wing_indices[wing_side]:
                    qpos_idx = self.model.jnt_qposadr[j]
                    joint_name = self.model.names[self.model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')

                    if 'deployment' in joint_name.lower():
                        # Deployment joint unfolds LAST (slowest)
                        # 2x speed - clamp to [0, 1] to avoid reverse motion
                        deploy_progress = self._smooth_step(min(1.0, progress * 2.0))
                        self.data.qpos[qpos_idx] = deploy_progress * target
                    elif 'hinge' in joint_name.lower():
                        # Far-end hinges unfold FIRST with DELAY and SPEED
                        hinge_idx = self._extract_hinge_index(joint_name)
                        if hinge_idx >= 0:
                            # 2x speed - expanded for 8 panels (7 hinges)
                            # Linear gradient: near-end hinges delay more, far-end hinges start earlier
                            # hinge0_1 (index 0): start_delay=54%, speed=1.0x (slowest, near body)
                            # hinge1_2 (index 1): start_delay=45%, speed=1.5x
                            # hinge2_3 (index 2): start_delay=36%, speed=2.0x
                            # hinge3_4 (index 3): start_delay=27%, speed=2.5x
                            # hinge4_5 (index 4): start_delay=18%, speed=3.0x
                            # hinge5_6 (index 5): start_delay=9%,  speed=3.5x
                            # hinge6_7 (index 6): start_delay=0%,  speed=4.0x (fastest, far from body)
                            start_delays = [0.54, 0.45, 0.36, 0.27, 0.18, 0.09, 0.0]
                            speed_factors = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
                            if hinge_idx < len(start_delays):
                                start_delay = start_delays[hinge_idx]
                                speed_factor = speed_factors[hinge_idx]
                            else:
                                # Fallback for unexpected hinge indices
                                start_delay = 0.0
                                speed_factor = 4.0

                            if progress > start_delay:
                                effective_progress = (progress - start_delay) / (1.0 - start_delay)
                                hinge_progress = min(1.0, effective_progress * speed_factor)
                            else:
                                hinge_progress = 0.0

                            joint_idx = j
                            if self.model.jnt_limited[joint_idx]:
                                jnt_range = self.model.jnt_range[joint_idx]
                                max_val = jnt_range[1]
                                if max_val > 0:
                                    self.data.qpos[qpos_idx] = (1 - self._smooth_step(hinge_progress)) * np.pi
                                else:
                                    self.data.qpos[qpos_idx] = (1 - self._smooth_step(hinge_progress)) * (-np.pi)

            mujoco.mj_forward(self.model, self.data)
            self.deployment_progress = progress
            self.render_frame()
            time.sleep(self.dt)
    
    def _apply_lock_damping(self):
        """Apply high damping to all wing joints to prevent backlash after deployment."""
        print("  Applying high damping to prevent backlash...")

        # Lock damping for wing joints - increased for stronger lock
        lock_damping = 2000.0  # Very high damping to lock joints in place

        locked_joints = []
        for wing_side in ['left', 'right']:
            for j in self.wing_indices[wing_side]:
                joint_name = self.model.names[self.model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')

                # Apply high damping to all wing joints (mount, deployment, hinge) to prevent backlash
                dof_idx = self.model.jnt_dofadr[j]
                self.model.dof_damping[dof_idx] = lock_damping
                locked_joints.append(f"{joint_name} (dof={dof_idx}, damping={lock_damping})")

        print(f"  Locking {len(locked_joints)} joints:")
        for j_info in locked_joints:
            print(f"    - {j_info}")
        print(f"  Joint damping set to {lock_damping:.1f} Nm·s/rad")

        # Lock deployment joints to target angle (one-way lock: prevent reverse rotation)
        # Get target angles from current qpos (deployment should be at target)
        print("  Locking deployment joints to prevent reverse rotation...")
        for wing_side in ['left', 'right']:
            for j in self.wing_indices[wing_side]:
                joint_name = self.model.names[self.model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')
                if 'deployment' in joint_name.lower():
                    # Get current position (should be at target)
                    qpos_idx = self.model.jnt_qposadr[j]
                    current_angle = self.data.qpos[qpos_idx]

                    # Lock joint to very narrow range around current angle (prevent reverse motion)
                    # This creates a one-way ratchet effect: joint can only move forward during deployment,
                    # then gets locked in place
                    if self.model.jnt_limited[j]:
                        lock_range = 0.001  # Very narrow range (~0.06°)
                        min_angle = max(0.0, current_angle - lock_range / 2)
                        max_angle = min(self.model.jnt_range[j][1], current_angle + lock_range / 2)
                        self.model.jnt_range[j] = [min_angle, max_angle]
                        print(f"    - {joint_name}: locked to [{min_angle:.4f}, {max_angle:.4f}] rad (~{np.degrees(min_angle):.2f}° to {np.degrees(max_angle):.2f}°)")

        print("  Deployment joints locked (one-way ratchet engaged)")

    @staticmethod
    def _smooth_step(t: float) -> float:
        """Smooth S-curve interpolation."""
        return t * t * (3 - 2 * t)

    @staticmethod
    def _extract_hinge_index(joint_name: str) -> int:
        """
        Extract hinge index from joint name.

        Joint name format: solar_wing_{side}_0_hinge{i}_{i+1}
        Returns hinge index (0, 1, 2, ...) or -1 if not found.

        Args:
            joint_name: Joint name string

        Returns:
            Hinge index (0 = nearest to body, higher = farther)
        """
        if 'hinge' not in joint_name.lower():
            return -1

        # Extract numbers from hinge name
        # Format: hinge0_1, hinge1_2, hinge2_3, hinge3_4
        parts = joint_name.split('_')
        for i, part in enumerate(parts):
            if part.startswith('hinge'):
                # Get the first number after 'hinge'
                hinge_part = part[5:]  # Remove 'hinge'
                if hinge_part.isdigit():
                    return int(hinge_part)
                # Try next part if it's a number
                if i + 1 < len(parts) and parts[i + 1].isdigit():
                    return int(parts[i + 1])
        return -1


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
        self.current_phase = -1  # Initialize to -1 to trigger phase 1 subtitle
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
                    
                    # Update phase name as subtitle in viewer
                    if self.viewer is not None:
                        # Use mjFONTSCALE_200 (200% scale) for larger readable text
                        font_val = int(mujoco.mjtFontScale.mjFONTSCALE_200)
                        pos_val = int(mujoco.mjtGridPos.mjGRID_TOPLEFT)
                        self.viewer.set_texts(
                            (font_val,
                             pos_val,
                             f"Phase {phase_idx + 1}: {phase['name']}",
                             f"Duration: {phase['duration']}s")
                        )
                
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
    # Always use base MuJoCoAnimator with restart support via stdin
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


class AstroMeshAnimator(MuJoCoAnimator):
    """
    Animator for AstroMesh umbrella system with move and deploy animations.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        fps: int = 30,
        record: bool = False,
        record_path: Optional[str] = None
    ):
        """
        Initialize AstroMesh animator.

        Args:
            model: MuJoCo model
            data: MuJoCo data
            fps: Frames per second
            record: Whether to record video
            record_path: Path to save video
        """
        super().__init__(model, data, fps, record, record_path)
        # Collect AstroMesh joint indices
        self.astromesh_joint_indices = []
        self._collect_astromesh_joints()
        # Find AstroMesh hub freejoint
        self.astromesh_freejoint_idx = None
        self.astromesh_qposadr = None
        self._collect_astromesh_freejoint()

    def _collect_astromesh_joints(self):
        """Collect all AstroMesh rib hinge joint indices."""
        for i in range(self.model.njnt):
            joint_name = self.model.names[self.model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
            # Match patterns: rib_0_hinge1, rib_1_hinge2, rib_5_hinge3, etc.
            if 'rib_' in joint_name.lower() and 'hinge' in joint_name.lower():
                self.astromesh_joint_indices.append(i)

        print(f"Found {len(self.astromesh_joint_indices)} AstroMesh hinge joints")

    def _collect_astromesh_freejoint(self):
        """Find AstroMesh hub freejoint index."""
        hub_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'astromesh_hub')
        if hub_body_id >= 0:
            self.astromesh_freejoint_idx = self.model.body_jntadr[hub_body_id]
            if self.astromesh_freejoint_idx >= 0:
                self.astromesh_qposadr = self.model.jnt_qposadr[self.astromesh_freejoint_idx]
                print(f"Found AstroMesh freejoint: idx={self.astromesh_freejoint_idx}, qposadr={self.astromesh_qposadr}")

    def set_astromesh_deployment(self, progress: float):
        """
        Set AstroMesh deployment progress.

        Args:
            progress: Deployment progress [0.0 = stowed, 1.0 = deployed]
        """
        for joint_idx in self.astromesh_joint_indices:
            min_angle, max_angle = self.model.jnt_range[joint_idx]
            qpos_idx = self.model.jnt_qposadr[joint_idx]
            # Interpolate from max (stowed) to min (deployed)
            self.data.qpos[qpos_idx] = max_angle - progress * (max_angle - min_angle)

        # Update forward kinematics
        mujoco.mj_forward(self.model, self.data)

    def set_astromesh_position(self, z_pos: float):
        """
        Set AstroMesh Z position (freejoint position).

        Args:
            z_pos: Z position [m]
        """
        # AstroMesh hub has freejoint, use its qposadr
        if self.astromesh_qposadr is not None:
            self.data.qpos[self.astromesh_qposadr:self.astromesh_qposadr+3] = [0, 0, z_pos]
        else:
            print("Warning: AstroMesh freejoint not found, cannot set position")

        # Update forward kinematics
        mujoco.mj_forward(self.model, self.data)

    def animate_move_and_deploy(
        self,
        start_z: float = -0.2,
        end_z: float = 1.0,
        move_duration: float = 5.0,
        deploy_duration: float = 10.0
    ):
        """
        Animate AstroMesh movement and deployment in two phases.

        Phase 1: Move from start_z to end_z
        Phase 2: Deploy ribs at end_z position

        Args:
            start_z: Starting Z position [m]
            end_z: Target Z position [m]
            move_duration: Movement duration [s]
            deploy_duration: Deployment duration [s]
        """
        if not self.viewer:
            print("Viewer not available. Cannot animate.")
            return

        print("\n" + "="*60)
        print("AstroMesh Move and Deploy Animation")
        print("="*60)

        # Phase 1: Movement
        print(f"\nPhase 1: Moving AstroMesh from Z={start_z}m to Z={end_z}m ({move_duration}s)")
        print("-" * 60)

        move_frames = int(move_duration * self.fps)
        for frame in range(move_frames):
            progress = frame / move_frames
            # Use smoothstep easing for smooth movement
            ease = progress * progress * (3 - 2 * progress)
            z_pos = start_z + ease * (end_z - start_z)

            self.set_astromesh_position(z_pos)
            self.render_frame()

        print(f"Movement complete. AstroMesh now at Z={end_z}m")

        # Phase 2: Deployment
        print(f"\nPhase 2: Deploying AstroMesh at Z={end_z}m ({deploy_duration}s)")
        print("-" * 60)

        deploy_frames = int(deploy_duration * self.fps)
        for frame in range(deploy_frames):
            progress = frame / deploy_frames
            # Use smoothstep easing for smooth deployment
            ease = progress * progress * (3 - 2 * progress)
            self.set_astromesh_deployment(ease)
            self.render_frame()

        print(f"Deployment complete. AstroMesh fully deployed.")
        print("="*60)

    def animate_deploy_only(self, duration: float = 10.0):
        """
        Animate AstroMesh deployment only (no movement).

        Args:
            duration: Deployment duration [s]
        """
        if not self.viewer:
            print("Viewer not available. Cannot animate.")
            return

        print(f"\nDeploying AstroMesh ({duration}s)...")
        print("-" * 60)

        deploy_frames = int(duration * self.fps)
        for frame in range(deploy_frames):
            progress = frame / deploy_frames
            ease = progress * progress * (3 - 2 * progress)
            self.set_astromesh_deployment(ease)
            self.render_frame()

        print(f"Deployment complete.")


def create_astromesh_animator(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    fps: int = 30
) -> AstroMeshAnimator:
    """
    Convenience function to create AstroMesh animator.

    Args:
        model: MuJoCo model
        data: MuJoCo data
        fps: Frames per second

    Returns:
        AstroMeshAnimator instance
    """
    return AstroMeshAnimator(model, data, fps)

