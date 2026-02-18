"""Kepler orbit utilities."""

import numpy as np
from typing import Callable, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .orbital_elements import OrbitalElements


def solve_kepler_equation(
    M: float,
    e: float,
    tol: float = 1e-10,
    max_iter: int = 100
) -> float:
    """Solve Kepler's equation: M = E - e*sin(E) for eccentric anomaly E.

    Uses Newton-Raphson iteration for fast convergence.

    Args:
        M: Mean anomaly [rad]
        e: Eccentricity
        tol: Convergence tolerance
        max_iter: Maximum iterations

    Returns:
        Eccentric anomaly E [rad]
    """
    # Initial guess
    if e < 0.8:
        E = M  # Low eccentricity
    else:
        E = np.pi  # High eccentricity

    # Newton-Raphson iteration
    for _ in range(max_iter):
        f = E - e * np.sin(E) - M
        df = 1 - e * np.cos(E)
        dE = f / df
        E = E - dE
        
        if abs(dE) < tol:
            return E

    raise RuntimeError(f"Kepler equation solver failed to converge after {max_iter} iterations")


def mean_anomaly_to_true_anomaly(M: float, e: float) -> float:
    """Convert mean anomaly to true anomaly.

    Args:
        M: Mean anomaly [rad]
        e: Eccentricity

    Returns:
        True anomaly [rad]
    """
    E = solve_kepler_equation(M, e)
    return 2 * np.arctan2(
        np.sqrt(1 + e) * np.sin(E / 2),
        np.sqrt(1 - e) * np.cos(E / 2)
    )


def true_anomaly_to_mean_anomaly(nu: float, e: float) -> float:
    """Convert true anomaly to mean anomaly.

    Args:
        nu: True anomaly [rad]
        e: Eccentricity

    Returns:
        Mean anomaly [rad]
    """
    E = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nu / 2))
    return E - e * np.sin(E)


def orbital_position(
    a: float,
    e: float,
    nu: float
) -> float:
    """Calculate orbital radius at given true anomaly.

    Args:
        a: Semi-major axis [m]
        e: Eccentricity
        nu: True anomaly [rad]

    Returns:
        Orbital radius [m]
    """
    p = a * (1 - e**2)  # Semi-latus rectum
    return p / (1 + e * np.cos(nu))


def orbital_velocity(
    a: float,
    e: float,
    r: float,
    mu: float = 3.986004418e14
) -> float:
    """Calculate orbital speed at given radius.

    Args:
        a: Semi-major axis [m]
        e: Eccentricity
        r: Current radius [m]
        mu: Gravitational parameter [m^3/s^2]

    Returns:
        Orbital speed [m/s]
    """
    return np.sqrt(mu * (2 / r - 1 / a))


def vis_viva(r: float, a: float, mu: float = 3.986004418e14) -> float:
    """Vis-viva equation: v^2 = mu * (2/r - 1/a).

    Args:
        r: Current orbital radius [m]
        a: Semi-major axis [m]
        mu: Gravitational parameter [m^3/s^2]

    Returns:
        Orbital speed squared [m^2/s^2]
    """
    return mu * (2 / r - 1 / a)


def escape_velocity(r: float, mu: float = 3.986004418e14) -> float:
    """Calculate escape velocity at given radius.

    Args:
        r: Distance from central body [m]
        mu: Gravitational parameter [m^3/s^2]

    Returns:
        Escape velocity [m/s]
    """
    return np.sqrt(2 * mu / r)


def circular_velocity(r: float, mu: float = 3.986004418e14) -> float:
    """Calculate circular orbit velocity at given radius.

    Args:
        r: Orbital radius [m]
        mu: Gravitational parameter [m^3/s^2]

    Returns:
        Circular orbit velocity [m/s]
    """
    return np.sqrt(mu / r)


def orbital_period(a: float, mu: float = 3.986004418e14) -> float:
    """Calculate orbital period using Kepler's third law.

    Args:
        a: Semi-major axis [m]
        mu: Gravitational parameter [m^3/s^2]

    Returns:
        Orbital period [s]
    """
    return 2 * np.pi * np.sqrt(a**3 / mu)


def ground_track(
    r: np.ndarray,
    v: np.ndarray,
    t: float,
    omega_earth: float = 7.292115e-5
) -> Tuple[float, float]:
    """Calculate ground track (latitude, longitude) for satellite position.

    Args:
        r: Position vector in ECI frame [m]
        v: Velocity vector in ECI frame [m/s]
        t: Time since reference epoch [s]
        omega_earth: Earth's rotation rate [rad/s]

    Returns:
        Tuple of (latitude, longitude) in [rad]
    """
    # Magnitude
    r_mag = np.linalg.norm(r)
    
    # Latitude (declination)
    lat = np.arcsin(r[2] / r_mag)
    
    # Right ascension (account for Earth rotation)
    ra = np.arctan2(r[1], r[0])
    lon = ra - omega_earth * t
    
    # Normalize to [-pi, pi]
    lon = ((lon + np.pi) % (2 * np.pi)) - np.pi
    
    return lat, lon


def hohmann_transfer(
    r1: float,
    r2: float,
    mu: float = 3.986004418e14
) -> Tuple[float, float, float, float]:
    """Calculate Hohmann transfer orbit parameters.

    Args:
        r1: Initial circular orbit radius [m]
        r2: Final circular orbit radius [m]
        mu: Gravitational parameter [m^3/s^2]

    Returns:
        Tuple of (transfer a, transfer time, delta_v1, delta_v2)
        - transfer_a: Semi-major axis of transfer orbit [m]
        - transfer_time: Time to complete transfer [s]
        - delta_v1: Velocity change at initial orbit [m/s]
        - delta_v2: Velocity change at final orbit [m/s]
    """
    # Transfer orbit semi-major axis
    a_transfer = (r1 + r2) / 2
    
    # Transfer time (half period of transfer orbit)
    t_transfer = np.pi * np.sqrt(a_transfer**3 / mu)
    
    # Velocities
    v1 = circular_velocity(r1, mu)
    v2 = circular_velocity(r2, mu)
    
    # Velocities at periapsis and apoapsis of transfer orbit
    v_transfer1 = np.sqrt(mu * (2 / r1 - 1 / a_transfer))
    v_transfer2 = np.sqrt(mu * (2 / r2 - 1 / a_transfer))
    
    # Delta-v requirements
    delta_v1 = abs(v_transfer1 - v1)
    delta_v2 = abs(v_transfer2 - v2)
    
    return a_transfer, t_transfer, delta_v1, delta_v2


def lambert_transfer(
    r1: np.ndarray,
    r2: np.ndarray,
    dt: float,
    mu: float = 3.986004418e14,
    direction: str = 'prograde'
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve Lambert's problem: find velocity vectors for transfer between two points.

    Args:
        r1: Initial position vector [m]
        r2: Final position vector [m]
        dt: Time of flight [s]
        mu: Gravitational parameter [m^3/s^2]
        direction: 'prograde' or 'retrograde'

    Returns:
        Tuple of (v1, v2) velocity vectors [m/s]
    """
    # This is a simplified implementation
    # Full implementation would use universal variables or Izzo's algorithm
    
    r1_mag = np.linalg.norm(r1)
    r2_mag = np.linalg.norm(r2)
    
    # Chord
    c = np.linalg.norm(r2 - r1)
    
    # Semi-perimeter
    s = (r1_mag + r2_mag + c) / 2
    
    # Semi-major axis (minimum energy)
    a_min = s / 2
    
    # Time of flight for minimum energy ellipse
    t_min = np.pi * np.sqrt(a_min**3 / mu)
    
    if dt < t_min:
        raise ValueError("Time of flight is less than minimum possible")
    
    # Approximate solution (simplified)
    # For production use, implement proper Lambert solver
    # This returns a linear approximation for demonstration
    
    v1 = (r2 - r1) / dt
    v2 = v1
    
    return v1, v2


class KeplerOrbit:
    """Keplerian orbit propagator."""

    def __init__(self, elements: 'OrbitalElements'):
        """Initialize Kepler orbit.

        Args:
            elements: Orbital elements defining the orbit
        """
        self.elements = elements
        self.mu = 3.986004418e14  # Earth's gravitational parameter

    def propagate(self, t: float) -> Tuple[np.ndarray, np.ndarray]:
        """Propagate orbit to time t.

        Args:
            t: Time [s]

        Returns:
            Tuple of (position, velocity) vectors [m], [m/s]
        """
        return self.elements.to_state_vector(t)

    def propagate_array(self, t_array: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Propagate orbit for array of times.

        Args:
            t_array: Array of times [s]

        Returns:
            Tuple of (positions, velocities) arrays
            positions: (N, 3) array of position vectors
            velocities: (N, 3) array of velocity vectors
        """
        n = len(t_array)
        positions = np.zeros((n, 3))
        velocities = np.zeros((n, 3))

        for i, t in enumerate(t_array):
            r, v = self.propagate(t)
            positions[i] = r
            velocities[i] = v

        return positions, velocities

    def get_true_anomaly(self, t: float) -> float:
        """Get true anomaly at time t.

        Args:
            t: Time [s]

        Returns:
            True anomaly [rad]
        """
        M = self.elements.mean_anomaly(t)
        return mean_anomaly_to_true_anomaly(M, self.elements.e)

    def get_radius(self, t: float) -> float:
        """Get orbital radius at time t.

        Args:
            t: Time [s]

        Returns:
            Orbital radius [m]
        """
        nu = self.get_true_anomaly(t)
        return orbital_position(self.elements.a, self.elements.e, nu)

    def get_altitude(self, t: float) -> float:
        """Get altitude above Earth's surface.

        Args:
            t: Time [s]

        Returns:
            Altitude [m]
        """
        r = self.get_radius(t)
        return r - 6378137.0  # Earth radius

    def get_ground_track(self, t: float) -> Tuple[float, float]:
        """Get ground track (latitude, longitude) at time t.

        Args:
            t: Time [s]

        Returns:
            Tuple of (latitude, longitude) in [rad]
        """
        r, v = self.propagate(t)
        return ground_track(r, v, t)

    def get_period(self) -> float:
        """Get orbital period.

        Returns:
            Period [s]
        """
        return orbital_period(self.elements.a, self.mu)

    def get_mean_motion(self) -> float:
        """Get mean motion.

        Returns:
            Mean motion [rad/s]
        """
        return np.sqrt(self.mu / self.elements.a**3)

    def sample_orbit(
        self,
        num_points: int = 100,
        num_periods: int = 1
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample orbit at regular intervals.

        Args:
            num_points: Number of points per period
            num_periods: Number of periods to sample

        Returns:
            Tuple of (times, positions, velocities)
        """
        period = self.get_period()
        t_array = np.linspace(0, num_periods * period, num_points * num_periods)
        positions, velocities = self.propagate_array(t_array)

        return t_array, positions, velocities

