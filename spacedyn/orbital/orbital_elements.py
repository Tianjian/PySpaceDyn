"""Orbital elements and conversions."""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class OrbitalElements:
    """Classical orbital elements (Keplerian elements).

    These six elements fully describe an orbit in 3D space.
    
    Attributes:
        a: Semi-major axis [m]
        e: Eccentricity [dimensionless, 0 <= e < 1 for closed orbits]
        i: Inclination [rad]
        omega: Argument of periapsis [rad]
        Omega: Longitude of ascending node [rad]
        M0: Mean anomaly at epoch [rad]
        epoch: Reference epoch [s]
    """
    a: float
    e: float
    i: float
    omega: float
    Omega: float
    M0: float
    epoch: float = 0.0

    def __post_init__(self):
        """Validate orbital elements."""
        if self.a <= 0:
            raise ValueError("Semi-major axis must be positive")
        if not 0 <= self.e < 1:
            raise ValueError("Eccentricity must be in range [0, 1)")
        if not 0 <= self.i <= np.pi:
            raise ValueError("Inclination must be in range [0, pi]")

    @property
    def period(self) -> float:
        """Calculate orbital period using Kepler's third law."""
        mu_earth = 3.986004418e14  # Earth's gravitational parameter [m^3/s^2]
        return 2 * np.pi * np.sqrt(self.a**3 / mu_earth)

    @property
    def mean_motion(self) -> float:
        """Calculate mean motion (average angular velocity)."""
        return 2 * np.pi / self.period

    @property
    def periapsis_radius(self) -> float:
        """Calculate radius at periapsis (closest approach)."""
        return self.a * (1 - self.e)

    @property
    def apoapsis_radius(self) -> float:
        """Calculate radius at apoapsis (farthest point)."""
        return self.a * (1 + self.e)

    @property
    def specific_energy(self) -> float:
        """Calculate specific orbital energy."""
        mu_earth = 3.986004418e14
        return -mu_earth / (2 * self.a)

    def mean_anomaly(self, t: float) -> float:
        """Calculate mean anomaly at time t.
        
        Args:
            t: Time [s]
            
        Returns:
            Mean anomaly [rad]
        """
        return self.M0 + self.mean_motion * (t - self.epoch)

    def to_state_vector(self, t: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Convert orbital elements to state vector (position, velocity).
        
        Args:
            t: Time at which to compute state [s]
            
        Returns:
            Tuple of (position, velocity) vectors [m], [m/s]
        """
        from .kepler import solve_kepler_equation
        
        # Mean anomaly
        M = self.mean_anomaly(t)
        
        # Solve Kepler's equation for eccentric anomaly
        E = solve_kepler_equation(M, self.e)
        
        # True anomaly
        nu = 2 * np.arctan2(
            np.sqrt(1 + self.e) * np.sin(E / 2),
            np.sqrt(1 - self.e) * np.cos(E / 2)
        )
        
        # Distance from central body
        r = self.a * (1 - self.e * np.cos(E))
        
        # Position and velocity in perifocal frame
        # p = a * (1 - e^2) is the semi-latus rectum
        p = self.a * (1 - self.e**2)
        h = np.sqrt(3.986004418e14 * p)  # Specific angular momentum
        mu = 3.986004418e14
        
        r_perifocal = np.array([
            r * np.cos(nu),
            r * np.sin(nu),
            0.0
        ])
        
        v_perifocal = np.array([
            -(mu / h) * np.sin(nu),
            (mu / h) * (self.e + np.cos(nu)),
            0.0
        ])
        
        # Rotation matrices
        c_O, s_O = np.cos(self.Omega), np.sin(self.Omega)
        c_w, s_w = np.cos(self.omega), np.sin(self.omega)
        c_i, s_i = np.cos(self.i), np.sin(self.i)
        
        R3_O = np.array([
            [c_O, -s_O, 0],
            [s_O,  c_O, 0],
            [0,    0,   1]
        ])
        
        R1_i = np.array([
            [1, 0,    0],
            [0, c_i, -s_i],
            [0, s_i,  c_i]
        ])
        
        R3_w = np.array([
            [c_w, -s_w, 0],
            [s_w,  c_w, 0],
            [0,    0,   1]
        ])
        
        # Total rotation matrix
        R = R3_O @ R1_i @ R3_w
        
        # Transform to inertial frame
        r_inertial = R @ r_perifocal
        v_inertial = R @ v_perifocal
        
        return r_inertial, v_inertial

    @staticmethod
    def from_state_vector(
        r: np.ndarray,
        v: np.ndarray,
        t: float = 0.0
    ) -> 'OrbitalElements':
        """Convert state vector to orbital elements.
        
        Args:
            r: Position vector [m]
            v: Velocity vector [m/s]
            t: Current time [s]
            
        Returns:
            OrbitalElements object
        """
        mu = 3.986004418e14
        
        # Specific angular momentum
        h_vec = np.cross(r, v)
        h = np.linalg.norm(h_vec)
        
        # Eccentricity vector
        e_vec = (np.cross(v, h_vec) / mu) - (r / np.linalg.norm(r))
        e = np.linalg.norm(e_vec)
        
        # Specific energy
        energy = np.linalg.norm(v)**2 / 2 - mu / np.linalg.norm(r)
        
        # Semi-major axis
        a = -mu / (2 * energy)
        
        # Inclination
        i = np.arccos(h_vec[2] / h)
        
        # Node vector
        n_vec = np.cross([0, 0, 1], h_vec)
        n = np.linalg.norm(n_vec)
        
        # Longitude of ascending node
        if n == 0:
            Omega = 0.0  # Equatorial orbit
        else:
            Omega = np.arccos(n_vec[0] / n)
            if n_vec[1] < 0:
                Omega = 2 * np.pi - Omega
        
        # Argument of periapsis
        if n == 0:
            omega = 0.0  # Equatorial orbit
        else:
            if e == 0:
                omega = 0.0  # Circular orbit
            else:
                omega = np.arccos(np.dot(n_vec, e_vec) / (n * e))
                if e_vec[2] < 0:
                    omega = 2 * np.pi - omega
        
        # True anomaly
        if e == 0:
            nu = 0.0  # Circular orbit
        else:
            nu = np.arccos(np.dot(e_vec, r) / (e * np.linalg.norm(r)))
            if np.dot(r, v) < 0:
                nu = 2 * np.pi - nu
        
        # Eccentric anomaly
        E = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nu / 2))
        
        # Mean anomaly
        M = E - e * np.sin(E)
        
        return OrbitalElements(
            a=a,
            e=e,
            i=i,
            omega=omega,
            Omega=Omega,
            M0=M,
            epoch=t
        )
