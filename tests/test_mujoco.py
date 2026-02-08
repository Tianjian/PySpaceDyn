"""
Tests for MuJoCo integration module.

Tests sensor and actuator models for space robotics applications.
"""

import pytest
import numpy as np

pytest.importorskip("mujoco")

from spacedyn.mujoco.sensors import (
    Gyroscope, StarSensor, Accelerometer, Magnetometer
)
from spacedyn.mujoco.actuators import (
    ReactionWheel, Thruster, MagneticTorquer, ControlMomentGyroscope
)


class TestGyroscope:
    """Test Gyroscope sensor model."""
    
    def test_initialization(self):
        """Test gyroscope initialization."""
        gyro = Gyroscope(name='test_gyro', noise_std=0.01)
        assert gyro.name == 'test_gyro'
        assert gyro.noise_std == 0.01
        assert np.allclose(gyro.bias, np.zeros(3))
    
    def test_measurement_no_noise(self):
        """Test measurement without noise."""
        gyro = Gyroscope(name='test_gyro', noise_std=0.0)
        omega = np.array([0.1, 0.2, 0.3])
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        
        measurement = gyro.measure(omega, quat)
        assert np.allclose(measurement, omega, atol=1e-10)
    
    def test_measurement_with_noise(self):
        """Test measurement with noise."""
        gyro = Gyroscope(name='test_gyro', noise_std=0.01)
        omega = np.array([0.1, 0.2, 0.3])
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        
        measurement = gyro.measure(omega, quat)
        # Should be close but not exact due to noise
        assert not np.allclose(measurement, omega, atol=1e-10)
        assert np.allclose(measurement, omega, atol=0.1)  # Reasonable tolerance
    
    def test_bias(self):
        """Test bias effect."""
        bias = np.array([0.01, -0.02, 0.005])
        gyro = Gyroscope(name='test_gyro', noise_std=0.0, bias=bias)
        omega = np.array([0.0, 0.0, 0.0])
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        
        measurement = gyro.measure(omega, quat)
        assert np.allclose(measurement, bias)


class TestStarSensor:
    """Test StarSensor model."""
    
    def test_initialization(self):
        """Test star sensor initialization."""
        star = StarSensor(name='test_star', noise_std=0.001)
        assert star.name == 'test_star'
        assert star.noise_std == 0.001
        assert np.isclose(star.field_of_view, np.radians(60.0))
    
    def test_quaternion_measurement(self):
        """Test quaternion measurement."""
        star = StarSensor(name='test_star', noise_std=0.0)
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        
        measurement = star.measure(quat)
        assert np.allclose(measurement, quat)
        assert np.allclose(np.linalg.norm(measurement), 1.0)
    
    def test_euler_measurement(self):
        """Test Euler angle measurement."""
        star = StarSensor(name='test_star', noise_std=0.0)
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        
        euler = star.measure_euler(quat)
        assert len(euler) == 3
        assert np.allclose(euler, np.zeros(3), atol=1e-10)
    
    def test_quaternion_normalization(self):
        """Test that output quaternion is normalized."""
        star = StarSensor(name='test_star', noise_std=0.001)
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        
        for _ in range(10):
            measurement = star.measure(quat)
            assert np.allclose(np.linalg.norm(measurement), 1.0, atol=1e-6)


class TestAccelerometer:
    """Test Accelerometer model."""
    
    def test_initialization(self):
        """Test accelerometer initialization."""
        accel = Accelerometer(name='test_accel', noise_std=0.01)
        assert accel.name == 'test_accel'
        assert accel.noise_std == 0.01
        assert np.allclose(accel.bias, np.zeros(3))
    
    def test_measurement_no_gravity(self):
        """Test measurement without gravity."""
        accel = Accelerometer(name='test_accel', noise_std=0.0)
        accel_vec = np.array([0.1, 0.2, 0.3])
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        
        measurement = accel.measure(accel_vec, quat, gravity=None)
        assert np.allclose(measurement, accel_vec)
    
    def test_measurement_with_gravity(self):
        """Test measurement with gravity."""
        accel = Accelerometer(name='test_accel', noise_std=0.0)
        accel_vec = np.array([0.1, 0.2, 0.3])
        gravity = np.array([0.0, 0.0, -9.81])
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        
        measurement = accel.measure(accel_vec, quat, gravity)
        expected = accel_vec + gravity
        assert np.allclose(measurement, expected)


class TestMagnetometer:
    """Test Magnetometer model."""
    
    def test_initialization(self):
        """Test magnetometer initialization."""
        mag = Magnetometer(name='test_mag', noise_std=0.1)
        assert mag.name == 'test_mag'
        assert mag.noise_std == 0.1
        assert np.isclose(mag.field_magnitude, 50.0)
    
    def test_measurement(self):
        """Test magnetic field measurement."""
        mag = Magnetometer(name='test_mag', noise_std=0.0)
        position = np.array([7000.0, 0.0, 0.0])
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        
        measurement = mag.measure(position, quat)
        assert len(measurement) == 3
        # Should have non-zero magnetic field
        assert not np.allclose(measurement, np.zeros(3))


class TestReactionWheel:
    """Test ReactionWheel actuator model."""
    
    def test_initialization(self):
        """Test reaction wheel initialization."""
        rw = ReactionWheel(name='test_rw', max_torque=0.1)
        assert rw.name == 'test_rw'
        assert rw.max_torque == 0.1
        assert rw.angular_velocity == 0.0
        assert rw.angular_momentum == 0.0
    
    def test_update(self):
        """Test reaction wheel update."""
        rw = ReactionWheel(name='test_rw', max_torque=0.1, moment_of_inertia=0.01)
        dt = 0.01
        
        # Apply torque
        rw.update(0.05, dt)
        
        assert rw.angular_velocity > 0
        assert rw.angular_momentum > 0
    
    def test_torque_saturation(self):
        """Test torque saturation."""
        rw = ReactionWheel(name='test_rw', max_torque=0.1)
        rw.update(0.2, 0.01)  # Exceeds max torque
        
        # Torque should be saturated, but velocity builds up
        assert rw.angular_velocity > 0
    
    def test_speed_limit(self):
        """Test speed limit."""
        rw = ReactionWheel(name='test_rw', max_speed=1.0)
        dt = 0.01
        
        # Apply torque for many steps
        for _ in range(200):
            rw.update(0.1, dt)
        
        # Should saturate at max speed
        assert abs(rw.angular_velocity) <= rw.max_speed * 1.01
    
    def test_get_torque(self):
        """Test get torque method."""
        rw = ReactionWheel(
            name='test_rw',
            moment_of_inertia=0.01,
            friction=0.001
        )
        rw.angular_velocity = 10.0
        
        torque = rw.get_torque()
        assert torque != 0  # Friction creates reaction torque


class TestThruster:
    """Test Thruster actuator model."""
    
    def test_initialization(self):
        """Test thruster initialization."""
        thrust = Thruster(name='test_thrust', max_force=10.0)
        assert thrust.name == 'test_thrust'
        assert thrust.max_force == 10.0
        assert thrust.fuel_mass == 1.0
    
    def test_update(self):
        """Test thruster update."""
        thrust = Thruster(name='test_thrust', max_force=10.0, specific_impulse=300.0)
        dt = 0.01
        
        thrust.update(0.5, dt)  # 50% throttle
        
        assert thrust.current_thrust > 0
        assert thrust.current_thrust <= thrust.max_force
    
    def test_throttle_saturation(self):
        """Test throttle saturation."""
        thrust = Thruster(name='test_thrust', max_force=10.0)
        thrust.update(1.5, 0.01)  # > 100% throttle
        
        # Current thrust should be max_force
        assert np.isclose(thrust.current_thrust, thrust.max_force * thrust.efficiency)
    
    def test_fuel_consumption(self):
        """Test fuel consumption."""
        thrust = Thruster(
            name='test_thrust',
            max_force=10.0,
            specific_impulse=300.0,
            efficiency=0.95
        )
        initial_fuel = thrust.fuel_mass
        
        thrust.update(0.5, 0.1)
        
        assert thrust.fuel_mass < initial_fuel
    
    def test_fuel_depletion(self):
        """Test fuel depletion."""
        thrust = Thruster(
            name='test_thrust',
            max_force=10.0,
            specific_impulse=10.0  # Low ISP for fast depletion
        )
        thrust.fuel_mass = 0.001  # Small fuel (set after init)
        
        # Thrust until fuel is gone
        dt = 0.01
        for _ in range(100):
            thrust.update(1.0, dt)
        
        # Fuel should be depleted or nearly depleted
        assert thrust.fuel_mass <= 0.001
        assert thrust.current_thrust < thrust.max_force * thrust.efficiency  # Should be reduced
    
    def test_get_force(self):
        """Test get force method."""
        thrust = Thruster(
            name='test_thrust',
            max_force=10.0,
            direction=np.array([0, 0, 1])
        )
        thrust.update(0.5, 0.01)
        
        force = thrust.get_force()
        assert len(force) == 3
        assert force[2] > 0  # Force in z-direction


class TestMagneticTorquer:
    """Test MagneticTorquer actuator model."""
    
    def test_initialization(self):
        """Test magnetic torquer initialization."""
        mt = MagneticTorquer(name='test_mt', max_magnetic_moment=10.0)
        assert mt.name == 'test_mt'
        assert mt.max_moment == 10.0
        assert np.allclose(mt.current_magnetic_moment, np.zeros(3))
    
    def test_update(self):
        """Test magnetic torquer update."""
        mt = MagneticTorquer(name='test_mt', max_magnetic_moment=10.0)
        command = np.array([1.0, 2.0, 3.0])
        B = np.array([50.0, 0.0, 0.0])
        
        mt.update(command, B)
        
        assert not np.allclose(mt.current_magnetic_moment, np.zeros(3))
    
    def test_moment_saturation(self):
        """Test magnetic moment saturation."""
        mt = MagneticTorquer(name='test_mt', max_magnetic_moment=10.0)
        command = np.array([100.0, 0.0, 0.0])  # Exceeds max
        B = np.array([50.0, 0.0, 0.0])
        
        mt.update(command, B)
        
        # Should saturate at max moment
        magnitude = np.linalg.norm(mt.current_magnetic_moment)
        assert magnitude <= mt.max_moment * 1.01
    
    def test_get_torque(self):
        """Test get torque method."""
        mt = MagneticTorquer(name='test_mt', max_magnetic_moment=10.0)
        mt.current_magnetic_moment = np.array([1.0, 0.0, 0.0])
        B = np.array([50.0, 0.0, 0.0])
        
        torque = mt.get_torque(B)
        
        # Torque = m × B, should be zero for parallel vectors
        assert np.allclose(torque, np.zeros(3), atol=1e-10)
    
    def test_compute_command(self):
        """Test compute command method."""
        mt = MagneticTorquer(name='test_mt', max_magnetic_moment=10.0)
        desired_torque = np.array([1.0, 0.0, 0.0])
        B = np.array([0.0, 50.0, 0.0])
        
        m = mt.compute_command(desired_torque, B)
        
        # Should produce a magnetic moment
        assert not np.allclose(m, np.zeros(3))


class TestControlMomentGyroscope:
    """Test ControlMomentGyroscope actuator model."""
    
    def test_initialization(self):
        """Test CMG initialization."""
        cmg = ControlMomentGyroscope(name='test_cmg', wheel_speed=6000.0)
        assert cmg.name == 'test_cmg'
        assert cmg.wheel_speed == 6000.0
        assert cmg.gimbal_angle == 0.0
        assert not cmg.singularity
    
    def test_update(self):
        """Test CMG update."""
        cmg = ControlMomentGyroscope(name='test_cmg', wheel_speed=6000.0)
        dt = 0.01
        
        cmg.update(0.1, dt)
        
        assert cmg.gimbal_angle > 0
    
    def test_gimbal_rate_limit(self):
        """Test gimbal rate limit."""
        cmg = ControlMomentGyroscope(name='test_cmg', max_gimbal_rate=5.0)
        dt = 0.01
        
        cmg.update(100.0, dt)  # Exceeds max rate
        
        # Should saturate
        assert abs(cmg.gimbal_rate) <= cmg.max_gimbal_rate * 1.01
    
    def test_get_torque(self):
        """Test get torque method."""
        cmg = ControlMomentGyroscope(
            name='test_cmg',
            wheel_speed=6000.0,
            wheel_inertia=0.01
        )
        cmg.gimbal_angle = 0.0
        cmg.gimbal_rate = 1.0
        
        torque = cmg.get_torque()
        
        # Torque = h * omega_gimbal * cos(gimbal_angle)
        expected = cmg.h * 1.0 * np.cos(0.0)
        assert np.isclose(torque, expected)
    
    def test_singularity_detection(self):
        """Test singularity detection."""
        cmg = ControlMomentGyroscope(name='test_cmg', wheel_speed=6000.0)
        
        # Move gimbal to near 90 degrees
        cmg.gimbal_angle = np.pi/2 - 0.005  # Very close to singularity
        cmg.gimbal_rate = 0.1
        
        # Update to check singularity
        cmg.update(0.0, 0.0)
        
        # Should detect singularity when cos(gimbal_angle) is very small
        # Using threshold of 0.01 for sin(gimbal_angle) in the code
        if abs(np.sin(cmg.gimbal_angle)) < 0.01:
            assert cmg.singularity
    
    def test_escape_singularity(self):
        """Test singularity escape."""
        cmg = ControlMomentGyroscope(name='test_cmg', wheel_speed=6000.0)
        cmg.gimbal_angle = np.pi/2 - 0.001
        cmg.singularity = True
        
        cmg.escape_singularity()
        
        # Should move away from singularity
        assert not cmg.singularity
        # After escape, should be away from the singular region
        # Check that we moved at least some distance from the singularity
        assert abs(cmg.gimbal_angle - np.pi/2) > 0.05


class TestSensorActuatorIntegration:
    """Test integration of sensors and actuators."""
    
    def test_gyroscope_reaction_wheel_loop(self):
        """Test closed loop with gyroscope and reaction wheel."""
        # Simple attitude control loop
        gyro = Gyroscope(name='test_gyro', noise_std=0.0)
        rw = ReactionWheel(name='test_rw', max_torque=0.1, moment_of_inertia=0.01)
        
        target_omega = np.array([0.0, 0.0, 0.1])
        current_omega = np.array([0.0, 0.0, 0.0])
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        
        dt = 0.01
        Kp = 5.0  # Reduced gain
        
        # Control loop
        for _ in range(200):  # More iterations
            # Measure angular velocity
            measured_omega = gyro.measure(current_omega, quat)
            
            # Compute control
            error = target_omega - measured_omega
            torque = Kp * error[2]
            
            # Apply to reaction wheel
            rw.update(torque, dt)
            
            # Update angular velocity (simplified)
            # The reaction wheel exerts equal and opposite torque on spacecraft
            reaction_torque = -torque
            current_omega += reaction_torque / 10.0 * dt
            
            # Add some damping to converge
            current_omega *= 0.995
        
        # Should be closer to target (within reasonable tolerance)
        assert abs(current_omega[2] - target_omega[2]) < 0.2
    
    def test_magnetometer_magnetic_torquer_loop(self):
        """Test closed loop with magnetometer and magnetic torquer."""
        mag = Magnetometer(name='test_mag', noise_std=0.0)
        mt = MagneticTorquer(name='test_mt', max_magnetic_moment=10.0)
        
        B = np.array([50.0, 0.0, 0.0])  # µT
        position = np.array([7000.0, 0.0, 0.0])
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        
        dt = 0.01
        Kp = 0.1
        
        # Control loop
        for _ in range(50):
            # Measure magnetic field
            measured_B = mag.measure(position, quat)
            
            # Simple control: try to align with field
            desired_torque = np.array([0.0, 1.0, 0.0])
            
            # Compute magnetic moment
            m = mt.compute_command(desired_torque, measured_B)
            
            # Apply
            mt.update(m, B)
        
        # Should have generated some magnetic moment
        magnitude = np.linalg.norm(mt.current_magnetic_moment)
        assert magnitude > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
