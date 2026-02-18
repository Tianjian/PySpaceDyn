"""Unit tests for RL environments."""

import numpy as np
import pytest
from spacedyn.rl.environments import (
    AttitudeControlEnv,
    TrajectoryTrackingEnv,
    GraspingEnv
)


class TestAttitudeControlEnv:
    """Tests for AttitudeControlEnv."""

    def test_init(self):
        """Test environment initialization."""
        env = AttitudeControlEnv(
            max_torque=1.0,
            max_angular_velocity=1.0,
            dt=0.01,
            max_steps=500
        )

        assert env.max_torque == 1.0
        assert env.max_angular_velocity == 1.0
        assert env.dt == 0.01
        assert env.max_steps == 500

    def test_reset(self):
        """Test environment reset."""
        env = AttitudeControlEnv()

        obs, info = env.reset()

        # Observation should have 11 elements: quat(4) + omega(3) + target_quat(4)
        assert len(obs) == 11
        assert isinstance(info, dict)

    def test_step(self):
        """Test environment step."""
        env = AttitudeControlEnv()
        env.reset()

        action = np.array([0.1, 0.1, 0.1])
        obs, reward, terminated, truncated, info = env.step(action)

        assert len(obs) == 11
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_action_clipping(self):
        """Test action clipping."""
        env = AttitudeControlEnv(max_torque=1.0)

        action = np.array([10.0, 10.0, 10.0])  # Way above limit
        clipped_action = env.clip_action(action)

        assert np.all(clipped_action <= 1.0)
        assert np.all(clipped_action >= -1.0)

    def test_episode_termination(self):
        """Test episode termination conditions."""
        env = AttitudeControlEnv()

        # Run until max steps
        obs, _ = env.reset()
        done_count = 0

        for _ in range(env.max_steps + 100):
            action = np.random.uniform(-1.0, 1.0, 3)
            obs, reward, terminated, truncated, info = env.step(action)

            if terminated or truncated:
                done_count += 1
                break

        assert done_count > 0

    def test_observation_space(self):
        """Test observation space."""
        env = AttitudeControlEnv()

        assert env.observation_space['type'] == 'Box'
        assert env.observation_space['shape'] == (11,)

    def test_action_space(self):
        """Test action space."""
        env = AttitudeControlEnv()

        assert env.action_space['type'] == 'Box'
        assert env.action_space['shape'] == (3,)


class TestTrajectoryTrackingEnv:
    """Tests for TrajectoryTrackingEnv."""

    def test_init(self):
        """Test environment initialization."""
        env = TrajectoryTrackingEnv(
            num_joints=2,
            max_torque=10.0,
            max_velocity=2.0,
            dt=0.01,
            max_steps=500
        )

        assert env.num_joints == 2
        assert env.max_torque == 10.0
        assert env.max_velocity == 2.0

    def test_reset(self):
        """Test environment reset."""
        env = TrajectoryTrackingEnv()

        obs, info = env.reset()

        # Observation: angles(2) + velocities(2) + target_angles(2) = 6
        assert len(obs) == 6

    def test_step(self):
        """Test environment step."""
        env = TrajectoryTrackingEnv()
        env.reset()

        action = np.array([1.0, 1.0])
        obs, reward, terminated, truncated, info = env.step(action)

        assert len(obs) == 6
        assert isinstance(reward, float)

    def test_trajectory_generation(self):
        """Test trajectory generation."""
        env = TrajectoryTrackingEnv(trajectory_type='sinusoidal')
        env.reset()

        # Track trajectory over multiple steps
        targets = []
        for _ in range(100):
            env._simulate()
            targets.append(env.target_angles.copy())

        targets = np.array(targets)

        # Trajectory should vary
        assert not np.allclose(targets, targets[0])

    def test_action_clipping(self):
        """Test action clipping."""
        env = TrajectoryTrackingEnv(max_torque=5.0)

        action = np.array([100.0, 100.0])
        clipped_action = env.clip_action(action)

        assert np.all(clipped_action <= 5.0)
        assert np.all(clipped_action >= -5.0)

    def test_different_trajectory_types(self):
        """Test different trajectory types."""
        for traj_type in ['sinusoidal', 'polynomial', 'random']:
            env = TrajectoryTrackingEnv(trajectory_type=traj_type)
            obs, info = env.reset()

            action = np.array([1.0, 1.0])
            obs, reward, terminated, truncated, info = env.step(action)

            assert len(obs) == 6


class TestGraspingEnv:
    """Tests for GraspingEnv."""

    def test_init(self):
        """Test environment initialization."""
        env = GraspingEnv(
            max_position_change=0.1,
            dt=0.01,
            max_steps=200
        )

        assert env.max_position_change == 0.1
        assert env.dt == 0.01
        assert env.max_steps == 200

    def test_reset(self):
        """Test environment reset."""
        env = GraspingEnv()

        obs, info = env.reset()

        # Observation: pos(3) + vel(3) + obj_pos(3) = 9
        assert len(obs) == 9

    def test_step(self):
        """Test environment step."""
        env = GraspingEnv()
        env.reset()

        action = np.array([0.05, 0.05, 0.05])
        obs, reward, terminated, truncated, info = env.step(action)

        assert len(obs) == 9
        assert isinstance(reward, float)

    def test_gripper_movement(self):
        """Test gripper position update."""
        env = GraspingEnv()
        env.reset()

        initial_pos = env.gripper_position.copy()

        action = np.array([0.05, 0.0, 0.0])
        env.step(action)

        # Gripper should have moved
        assert not np.array_equal(env.gripper_position, initial_pos)

    def test_action_clipping(self):
        """Test action clipping."""
        env = GraspingEnv(max_position_change=0.1)

        action = np.array([1.0, 1.0, 1.0])
        clipped_action = env.clip_action(action)

        assert np.all(clipped_action <= 0.1)
        assert np.all(clipped_action >= -0.1)

    def test_grasp_success(self):
        """Test grasp success condition."""
        env = GraspingEnv(grasp_distance_threshold=0.1, grasp_success=True)
        env.reset()

        # Move gripper to object position
        env.gripper_position = env.object_position.copy()

        terminated = env._is_terminated()
        assert terminated == True

    def test_reward_types(self):
        """Test different reward types."""
        for reward_type in ['distance', 'dense', 'sparse']:
            env = GraspingEnv(reward_type=reward_type)
            env.reset()

            action = np.array([0.0, 0.0, 0.0])
            obs, reward, terminated, truncated, info = env.step(action)

            assert isinstance(reward, float)


class TestEnvCompatibility:
    """Tests for environment compatibility."""

    def test_gym_api_compatibility(self):
        """Test Gym/Gymnasium API compatibility."""
        env = AttitudeControlEnv()

        # Should support reset() and step()
        obs, info = env.reset()
        assert hasattr(env, 'reset')
        assert hasattr(env, 'step')

        # Step should return 5 elements
        action = np.array([0.0, 0.0, 0.0])
        result = env.step(action)
        assert len(result) == 5

    def test_multiple_episodes(self):
        """Test running multiple episodes."""
        env = AttitudeControlEnv(max_steps=10)

        for _ in range(5):
            obs, info = env.reset()
            total_reward = 0

            for _ in range(env.max_steps):
                action = np.random.uniform(-1.0, 1.0, 3)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward

                if terminated or truncated:
                    break

            assert total_reward != 0

    def test_seed_reset(self):
        """Test reset with seed."""
        env = AttitudeControlEnv()

        obs1, _ = env.reset(seed=42)
        obs2, _ = env.reset(seed=42)

        np.testing.assert_array_almost_equal(obs1, obs2)

    def test_close(self):
        """Test close method."""
        env = AttitudeControlEnv()

        # Should not raise exception
        env.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
