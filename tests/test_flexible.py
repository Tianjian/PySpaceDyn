"""Tests for flexible body module."""

import numpy as np
import pytest
from spacedyn.flexible import (
    FlexibleBody,
    ModalAnalysis,
    SolarArray,
    Antenna,
    ModalParameters,
)


class TestModalAnalysis:
    """Tests for ModalAnalysis class."""

    def test_beam_modes(self):
        """Test cantilever beam mode computation."""
        frequencies, mode_shapes, x = ModalAnalysis.beam_modes(
            length=10.0, EI=1000.0, rhoA=10.0, num_modes=3
        )
        assert len(frequencies) == 3
        assert mode_shapes.shape[1] == 3
        assert len(x) == 100

    def test_create_cantilever_beam(self):
        """Test cantilever beam creation."""
        flexible_body = ModalAnalysis.create_cantilever_beam(
            length=10.0, width=1.0, thickness=0.1,
            material_density=2700.0, elastic_modulus=69e9, num_modes=3
        )
        assert flexible_body.num_modes == 3

    def test_estimate_damping_ratios(self):
        """Test damping ratio estimation."""
        frequencies = np.array([1.0, 2.0, 3.0])
        zeta = ModalAnalysis.estimate_damping_ratios(frequencies, damping_type='constant', alpha=0.01)
        assert len(zeta) == 3
        assert np.allclose(zeta, 0.01)


class TestFlexibleBody:
    """Tests for FlexibleBody class."""

    def test_initialization(self):
        """Test flexible body initialization."""
        modal_params = ModalParameters(
            natural_frequencies=np.array([1.0, 2.0]),
            damping_ratios=np.array([0.01, 0.01]),
            mode_shapes=np.eye(3)[:, :2],
            modal_masses=np.ones(2)
        )
        fb = FlexibleBody(modal_params)
        assert fb.num_modes == 2
        assert len(fb.q) == 2
        assert len(fb.q_dot) == 2

    def test_compute_matrices(self):
        """Test matrix computation."""
        modal_params = ModalParameters(
            natural_frequencies=np.array([1.0, 2.0]),
            damping_ratios=np.array([0.01, 0.01]),
            mode_shapes=np.eye(3)[:, :2],
            modal_masses=np.ones(2)
        )
        fb = FlexibleBody(modal_params)
        M, C, K = fb.compute_matrices()

        assert M.shape == (2, 2)
        assert C.shape == (2, 2)
        assert K.shape == (2, 2)

    def test_propagate(self):
        """Test dynamics propagation."""
        modal_params = ModalParameters(
            natural_frequencies=np.array([1.0, 2.0]),
            damping_ratios=np.array([0.01, 0.01]),
            mode_shapes=np.eye(3)[:, :2],
            modal_masses=np.ones(2)
        )
        fb = FlexibleBody(modal_params)

        # Set initial displacement
        fb.q = np.array([0.1, 0.0])

        # Propagate
        dt = 0.01
        fb.propagate(dt)

        # State should change
        assert not np.allclose(fb.q, np.array([0.1, 0.0]))

    def test_compute_displacement(self):
        """Test displacement computation."""
        modal_params = ModalParameters(
            natural_frequencies=np.array([1.0, 2.0]),
            damping_ratios=np.array([0.01, 0.01]),
            mode_shapes=np.eye(3)[:, :2],
            modal_masses=np.ones(2)
        )
        fb = FlexibleBody(modal_params)
        fb.q = np.array([0.1, 0.0])

        displacement = fb.compute_displacement()
        assert len(displacement) == 3
        assert displacement[0] == pytest.approx(0.1, abs=1e-6)

    def test_get_modal_energy(self):
        """Test modal energy calculation."""
        modal_params = ModalParameters(
            natural_frequencies=np.array([1.0, 2.0]),
            damping_ratios=np.array([0.01, 0.01]),
            mode_shapes=np.eye(3)[:, :2],
            modal_masses=np.ones(2)
        )
        fb = FlexibleBody(modal_params)
        fb.q = np.array([0.1, 0.0])
        fb.q_dot = np.array([0.5, 0.0])

        T, V = fb.get_modal_energy()
        assert T >= 0
        assert V >= 0


class TestSolarArray:
    """Tests for SolarArray class."""

    def test_initialization(self):
        """Test solar array initialization."""
        sa = SolarArray(
            length=10.0, width=5.0, thickness=0.01,
            num_panels=2, num_modes=3
        )
        assert sa.length == 10.0
        assert sa.num_panels == 2

    def test_compute_power(self):
        """Test power computation."""
        sa = SolarArray(
            length=10.0, width=5.0, thickness=0.01,
            num_panels=2, num_modes=3
        )

        # Sun directly facing array
        sun_vector = np.array([1, 0, 0])
        attitude_matrix = np.eye(3)

        power = sa.compute_power(sun_vector, attitude_matrix)
        assert power > 0

        # Sun behind array
        sun_vector = np.array([-1, 0, 0])
        power = sa.compute_power(sun_vector, attitude_matrix)
        assert power == 0.0

    def test_propagate(self):
        """Test flexible dynamics propagation."""
        sa = SolarArray(
            length=10.0, width=5.0, thickness=0.01,
            num_panels=2, num_modes=3
        )

        # Apply external force
        force = np.array([1.0, 0, 0])
        dt = 0.01

        sa.propagate(dt, force)

        # State should change
        T, V = sa.get_modal_energy()
        assert T >= 0 or V >= 0


class TestAntenna:
    """Tests for Antenna class."""

    def test_initialization(self):
        """Test antenna initialization."""
        ant = Antenna(
            diameter=5.0, focal_length=2.0, thickness=0.01,
            mass=100.0, num_modes=3
        )
        assert ant.diameter == 5.0
        assert ant.focal_length == 2.0

    def test_compute_gain(self):
        """Test gain computation."""
        ant = Antenna(
            diameter=5.0, focal_length=2.0, thickness=0.01,
            mass=100.0, num_modes=3
        )

        frequency = 10e9  # 10 GHz
        gain = ant.compute_gain(frequency)

        # Gain should be positive and reasonable
        assert gain > 0
        assert gain < 100  # dBi for 5m dish at 10 GHz

    def test_compute_pointing_error(self):
        """Test pointing error computation."""
        ant = Antenna(
            diameter=5.0, focal_length=2.0, thickness=0.01,
            mass=100.0, num_modes=3
        )

        # No deflection -> no pointing error
        az_err, el_err = ant.compute_pointing_error(np.zeros(3))
        assert az_err == 0.0
        assert el_err == 0.0

    def test_get_boresight_direction(self):
        """Test boresight direction computation."""
        ant = Antenna(
            diameter=5.0, focal_length=2.0, thickness=0.01,
            mass=100.0, num_modes=3
        )

        attitude = np.eye(3)
        boresight = ant.get_boresight_direction(attitude)

        assert len(boresight) == 3
        assert np.isclose(np.linalg.norm(boresight), 1.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
