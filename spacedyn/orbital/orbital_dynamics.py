"""Orbital dynamics with perturbations."""

import numpy as np
from typing import Tuple, List, Callable, Optional
from .orbital_elements import OrbitalElements


class OrbitalDynamics:
    """Orbital dynamics with perturbations and maneuvers."""

    # Earth parameters
    MU_EARTH = 3.986004418e14  # Gravitational parameter [m^3/s^2]
    R_EARTH = 6378137.0  # Earth radius [m]
    J2 = 1.08263e-3  # J2 oblateness coefficient
    OMEGA_EARTH = 7.292115e-5  # Earth rotation rate [rad/s]

    @staticmethod
    def two_body_acceleration(r: np.ndarray) -> np.ndarray:
        """Calculate acceleration due to two-body (point mass) gravity.

        Args:
            r: Position vector [m]

        Returns:
            Acceleration vector [m/s^2]
        """
        r_mag = np.linalg.norm(r)
        return -OrbitalDynamics.MU_EARTH * r / r_mag**3

    @staticmethod
    def j2_perturbation(
        r: np.ndarray,
        mu: float = MU_EARTH,
        j2: float = J2,
        R: float = R_EARTH
    ) -> np.ndarray:
        """Calculate J2 perturbation acceleration.

        J2 accounts for Earth's oblateness and causes secular drift in orbital elements.

        Args:
            r: Position vector [m]
            mu: Gravitational parameter [m^3/s^2]
            j2: J2 coefficient
            R: Reference radius [m]

        Returns:
            Perturbation acceleration vector [m/s^2]
        """
        x, y, z = r
        r2 = np.sum(r**2)
        r_mag = np.sqrt(r2)
        z2 = z**2

        # Precomputed terms
        factor = 1.5 * j2 * mu * R**2 / (r_mag**5)
        z_factor = 5 * z2 / r2

        ax = factor * x * (z_factor - 1)
        ay = factor * y * (z_factor - 1)
        az = factor * z * (z_factor - 3)

        return np.array([ax, ay, az])

    @staticmethod
    def atmospheric_drag(
        r: np.ndarray,
        v: np.ndarray,
        mass: float,
        area: float,
        Cd: float,
        rho_func: Optional[Callable[[float], float]] = None
    ) -> np.ndarray:
        """Calculate atmospheric drag acceleration.

        Args:
            r: Position vector [m]
            v: Velocity vector [m/s]
            mass: Spacecraft mass [kg]
            area: Cross-sectional area [m^2]
            Cd: Drag coefficient
            rho_func: Atmospheric density function (altitude -> density)
                     If None, uses simple exponential model

        Returns:
            Drag acceleration vector [m/s^2]
        """
        v_mag = np.linalg.norm(v)
        if v_mag == 0:
            return np.zeros(3)

        altitude = np.linalg.norm(r) - OrbitalDynamics.R_EARTH

        # Atmospheric density model (exponential)
        if rho_func is None:
            # Simple exponential atmosphere
            scale_height = 8500.0  # m
            rho0 = 1.225  # kg/m^3 at sea level
            
            if altitude < 0:
                rho = rho0
            elif altitude > 1000000:  # Above 1000 km
                rho = 0.0
            else:
                rho = rho0 * np.exp(-altitude / scale_height)
        else:
            rho = rho_func(altitude)

        if rho == 0:
            return np.zeros(3)

        # Drag force
        drag_force = -0.5 * rho * v_mag**2 * Cd * area * (v / v_mag)

        return drag_force / mass

    @staticmethod
    def solar_radiation_pressure(
        r: np.ndarray,
        mass: float,
        area: float,
        Cr: float = 1.8
    ) -> np.ndarray:
        """Calculate solar radiation pressure acceleration.

        Args:
            r: Position vector from Earth [m]
            mass: Spacecraft mass [kg]
            area: Cross-sectional area [m^2]
            Cr: Radiation pressure coefficient (1.0-2.0)

        Returns:
            Acceleration due to SRP [m/s^2]
        """
        # Solar radiation pressure at 1 AU
        P0 = 4.56e-6  # N/m^2

        # Distance from Earth to Sun (simplified: 1 AU)
        r_sun = 1.496e11  # m

        # Direction from Earth to Sun (simplified: along x-axis)
        sun_dir = np.array([1.0, 0.0, 0.0])

        # Force
        force = P0 * Cr * area * sun_dir

        return force / mass

    @staticmethod
    def third_body_perturbation(
        r: np.ndarray,
        r_body: np.ndarray,
        mu_body: float
    ) -> np.ndarray:
        """Calculate third-body gravitational perturbation.

        Args:
            r: Spacecraft position [m]
            r_body: Third body position [m]
            mu_body: Third body gravitational parameter [m^3/s^2]

        Returns:
            Perturbation acceleration [m/s^2]
        """
        r_spacecraft_to_body = r_body - r
        r_scb_mag = np.linalg.norm(r_spacecraft_to_body)
        r_mag = np.linalg.norm(r)

        # Third body acceleration
        a_direct = mu_body * r_spacecraft_to_body / r_scb_mag**3
        a_indirect = -mu_body * r_body / np.linalg.norm(r_body)**3

        return a_direct + a_indirect

    @staticmethod
    def propagate(
        state: np.ndarray,
        dt: float,
        perturbations: Optional[List[str]] = None,
        **perturb_params
    ) -> np.ndarray:
        """Propagate orbital state using Runge-Kutta 4 integration.

        Args:
            state: State vector [rx, ry, rz, vx, vy, vz]
            dt: Time step [s]
            perturbations: List of perturbation types to include
                          ['j2', 'drag', 'srp', 'lunar', 'solar']
            **perturb_params: Parameters for perturbations
                            (mass, area, Cd, etc.)

        Returns:
            New state vector
        """
        if perturbations is None:
            perturbations = []

        def derivatives(s):
            r = s[:3]
            v = s[3:]

            # Two-body acceleration
            acc = OrbitalDynamics.two_body_acceleration(r)

            # Add perturbations
            if 'j2' in perturbations:
                acc += OrbitalDynamics.j2_perturbation(r)

            if 'drag' in perturbations:
                mass = perturb_params.get('mass', 1000.0)
                area = perturb_params.get('area', 1.0)
                Cd = perturb_params.get('Cd', 2.2)
                acc += OrbitalDynamics.atmospheric_drag(r, v, mass, area, Cd)

            if 'srp' in perturbations:
                mass = perturb_params.get('mass', 1000.0)
                area = perturb_params.get('area', 1.0)
                Cr = perturb_params.get('Cr', 1.8)
                acc += OrbitalDynamics.solar_radiation_pressure(r, mass, area, Cr)

            if 'lunar' in perturbations:
                mu_lunar = 4.9048695e12
                # Simplified: assume Moon at fixed position
                r_lunar = np.array([3.844e8, 0, 0])
                acc += OrbitalDynamics.third_body_perturbation(r, r_lunar, mu_lunar)

            if 'solar' in perturbations:
                mu_solar = 1.32712440018e20
                # Simplified: assume Sun at fixed position
                r_solar = np.array([1.496e11, 0, 0])
                acc += OrbitalDynamics.third_body_perturbation(r, r_solar, mu_solar)

            return np.concatenate([v, acc])

        # RK4 integration
        k1 = derivatives(state)
        k2 = derivatives(state + 0.5 * dt * k1)
        k3 = derivatives(state + 0.5 * dt * k2)
        k4 = derivatives(state + dt * k3)

        return state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    @staticmethod
    def compute_secular_rates(
        a: float,
        e: float,
        i: float
    ) -> Tuple[float, float, float]:
        """Compute secular rates due to J2 perturbation.

        Args:
            a: Semi-major axis [m]
            e: Eccentricity
            i: Inclination [rad]

        Returns:
            Tuple of (Omega_dot, omega_dot, M_dot) rates [rad/s]
        """
        mu = OrbitalDynamics.MU_EARTH
        j2 = OrbitalDynamics.J2
        R = OrbitalDynamics.R_EARTH

        n = np.sqrt(mu / a**3)  # Mean motion
        p = a * (1 - e**2)  # Semi-latus rectum

        # Precession of ascending node
        Omega_dot = -1.5 * n * j2 * (R / p)**2 * np.cos(i)

        # Rotation of periapsis
        omega_dot = 0.75 * n * j2 * (R / p)**2 * (4 - 5 * np.sin(i)**2)

        # Mean anomaly rate (includes secular effect)
        M_dot = n + 0.75 * n * j2 * (R / p)**2 * np.sqrt(1 - e**2) * (3 * np.cos(i)**2 - 1)

        return Omega_dot, omega_dot, M_dot

    @staticmethod
    def station_keeping_delta_v(
        orbit: OrbitalElements,
        duration: float
    ) -> float:
        """Estimate delta-V needed for station keeping.

        Args:
            orbit: Orbital elements
            duration: Duration of mission [s]

        Returns:
            Total delta-V requirement [m/s]
        """
        # J2 perturbation causes drift in Omega and omega
        Omega_dot, omega_dot, _ = OrbitalDynamics.compute_secular_rates(
            orbit.a, orbit.e, orbit.i
        )

        # Simple estimation: correct accumulated drift over duration
        # For more accurate results, use numerical simulation

        # Assume we need to correct RAAN and argument of periapsis
        delta_Omega = abs(Omega_dot) * duration
        delta_omega = abs(omega_dot) * duration

        # Approximate delta-V to correct drifts
        # (simplified - actual analysis depends on mission requirements)
        n = np.sqrt(OrbitalDynamics.MU_EARTH / orbit.a**3)
        delta_v = n * orbit.a * (delta_Omega + delta_omega)

        return delta_v

    @staticmethod
    def lifetime_estimate(
        a: float,
        e: float,
        mass: float,
        area: float,
        Cd: float = 2.2
    ) -> float:
        """Estimate orbital lifetime due to atmospheric drag.

        Simplified model using average atmospheric density.

        Args:
            a: Semi-major axis [m]
            e: Eccentricity
            mass: Spacecraft mass [kg]
            area: Cross-sectional area [m^2]
            Cd: Drag coefficient

        Returns:
            Estimated lifetime [s]
        """
        # Altitude
        h = a - OrbitalDynamics.R_EARTH

        if h > 1000000:  # Above 1000 km
            return np.inf

        # Simplified exponential decay model
        scale_height = 8500.0  # m
        rho0 = 1.225  # kg/m^3

        # Average density at orbit
        rho_avg = rho0 * np.exp(-h / scale_height)

        # Decay rate (simplified)
        v = np.sqrt(OrbitalDynamics.MU_EARTH / a)
        da_dt = -(rho_avg * v * area * Cd / mass) * a

        # Time to decay from a to R_EARTH
        if da_dt >= 0:
            return np.inf

        lifetime = (a - OrbitalDynamics.R_EARTH) / abs(da_dt)

        return lifetime
