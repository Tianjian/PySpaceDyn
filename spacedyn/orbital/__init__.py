"""Orbital dynamics module."""

from .orbital_dynamics import OrbitalDynamics
from .attitude_dynamics import AttitudeDynamics, AttitudeState
from .orbital_elements import OrbitalElements
from .kepler import (
    KeplerOrbit,
    solve_kepler_equation,
    mean_anomaly_to_true_anomaly,
    true_anomaly_to_mean_anomaly,
    orbital_position,
    orbital_velocity,
    vis_viva,
    escape_velocity,
    circular_velocity,
    orbital_period,
    ground_track,
    hohmann_transfer,
    lambert_transfer,
)

# Add hohmann_transfer to OrbitalDynamics for convenience
OrbitalDynamics.hohmann_transfer = staticmethod(hohmann_transfer)

__all__ = [
    "OrbitalDynamics",
    "AttitudeDynamics",
    "AttitudeState",
    "OrbitalElements",
    "KeplerOrbit",
    "solve_kepler_equation",
    "mean_anomaly_to_true_anomaly",
    "true_anomaly_to_mean_anomaly",
    "orbital_position",
    "orbital_velocity",
    "vis_viva",
    "escape_velocity",
    "circular_velocity",
    "orbital_period",
    "ground_track",
    "hohmann_transfer",
    "lambert_transfer",
]
