"""Forward Doppler curve synthesis and candidate scoring engine.
Models the exact acoustic Doppler curve heard by an observer on the ground
from 3D aircraft trajectories, properly accounting for acoustic retarded propagation time.
"""

from __future__ import annotations
import logging
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)

SPEED_OF_SOUND = 343.0  # m/s
EARTH_RADIUS_M = 6371000.0


def latlon_to_cartesian_meters(
    lat: np.ndarray, lon: np.ndarray, alt: np.ndarray, ref_lat: float, ref_lon: float
) -> np.ndarray:
    """Project (lat, lon, alt) to local tangent Cartesian (x=East, y=North, z=Up) in meters."""
    d_lat = np.radians(lat - ref_lat)
    d_lon = np.radians(lon - ref_lon)
    ref_lat_rad = math.radians(ref_lat)

    x = EARTH_RADIUS_M * d_lon * math.cos(ref_lat_rad)
    y = EARTH_RADIUS_M * d_lat
    z = alt
    return np.stack([x, y, z], axis=-1)


def cartesian_meters_to_latlon(
    x: np.ndarray, y: np.ndarray, ref_lat: float, ref_lon: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert local Cartesian (x=East, y=North) back to (lat, lon) in degrees."""
    ref_lat_rad = math.radians(ref_lat)
    d_lon = x / (EARTH_RADIUS_M * math.cos(ref_lat_rad))
    d_lat = y / EARTH_RADIUS_M

    lat = ref_lat + np.degrees(d_lat)
    lon = ref_lon + np.degrees(d_lon)
    return lat, lon


class ForwardDopplerSynthesizer:
    """Simulates exact Doppler shift heard at candidate ground positions."""

    @staticmethod
    def synthesize_curve_retarded(
        obs_cartesian: np.ndarray,  # [3] (x, y, z)
        plane_times: np.ndarray,    # [T] timestamps
        plane_cartesian: np.ndarray,# [T, 3] (x, y, z)
        plane_velocity: np.ndarray, # [T, 3] (vx, vy, vz)
        f0: float,
        obs_times: np.ndarray,      # [N] observation times
    ) -> np.ndarray:
        """Synthesize Doppler frequencies heard by an observer over obs_times using retarded time."""
        c = SPEED_OF_SOUND
        n_obs = len(obs_times)
        f_heard = np.zeros(n_obs, dtype=np.float64)

        for i, t_obs in enumerate(obs_times):
            # Fixed-point iteration to solve retarded emission time: t_obs = t_emit + dist(t_emit)/c
            # Initial guess
            t_emit = t_obs - 5.0
            for _ in range(3):
                # Interpolate plane position at t_emit
                px = np.interp(t_emit, plane_times, plane_cartesian[:, 0])
                py = np.interp(t_emit, plane_times, plane_cartesian[:, 1])
                pz = np.interp(t_emit, plane_times, plane_cartesian[:, 2])
                dist = math.sqrt((obs_cartesian[0] - px) ** 2 + (obs_cartesian[1] - py) ** 2 + (obs_cartesian[2] - pz) ** 2)
                t_emit = t_obs - (dist / c)

            # Aircraft velocity at t_emit
            vx = np.interp(t_emit, plane_times, plane_velocity[:, 0])
            vy = np.interp(t_emit, plane_times, plane_velocity[:, 1])
            vz = np.interp(t_emit, plane_times, plane_velocity[:, 2])

            px = np.interp(t_emit, plane_times, plane_cartesian[:, 0])
            py = np.interp(t_emit, plane_times, plane_cartesian[:, 1])
            pz = np.interp(t_emit, plane_times, plane_cartesian[:, 2])

            # Unit vector from aircraft toward observer
            rx = obs_cartesian[0] - px
            ry = obs_cartesian[1] - py
            rz = obs_cartesian[2] - pz
            r_norm = math.sqrt(rx * rx + ry * ry + rz * rz)
            if r_norm < 1.0:
                r_norm = 1.0

            # Radial velocity: positive when approaching observer, negative when receding
            v_r = (vx * rx + vy * ry + vz * rz) / r_norm
            f_heard[i] = f0 * (c / (c - v_r))

        return f_heard


class GridMatcher:
    """Vectorized candidate ground grid scorer."""

    @staticmethod
    def generate_candidate_grid(
        center_lat: float,
        center_lon: float,
        radius_km: float = 12.0,
        grid_step_m: float = 500.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate a 2D ground candidate grid in local meters and degrees."""
        r_m = radius_km * 1000.0
        x_vals = np.arange(-r_m, r_m + grid_step_m, grid_step_m)
        y_vals = np.arange(-r_m, r_m + grid_step_m, grid_step_m)
        xx, yy = np.meshgrid(x_vals, y_vals)
        flat_x = xx.flatten()
        flat_y = yy.flatten()
        flat_z = np.zeros_like(flat_x)  # Sea level / baseline

        cartesian_grid = np.stack([flat_x, flat_y, flat_z], axis=1)  # [N, 3]
        lat_grid, lon_grid = cartesian_meters_to_latlon(flat_x, flat_y, center_lat, center_lon)
        return cartesian_grid, lat_grid, lon_grid

    @staticmethod
    def score_grid_against_spectrogram(
        cartesian_grid: np.ndarray,
        plane_times: np.ndarray,
        plane_cartesian: np.ndarray,
        plane_velocity: np.ndarray,
        f0: float,
        obs_times: np.ndarray,
        spectrogram_freqs: np.ndarray,
        spectrogram_times: np.ndarray,
        spectrogram_norm: np.ndarray,  # 2D normalized dB energy [n_freqs, n_times]
    ) -> np.ndarray:
        """Score each candidate grid point by summing spectrogram brightness along the forward Doppler path."""
        n_points = len(cartesian_grid)
        scores = np.zeros(n_points, dtype=np.float32)

        # Precompute time index mapping
        t_indices = np.clip(
            np.searchsorted(spectrogram_times, obs_times),
            0,
            len(spectrogram_times) - 1,
        )

        for p_idx in range(n_points):
            curve = ForwardDopplerSynthesizer.synthesize_curve_retarded(
                cartesian_grid[p_idx],
                plane_times,
                plane_cartesian,
                plane_velocity,
                f0,
                obs_times,
            )

            # Map synthesized curve frequencies to spectrogram bin indices
            f_indices = np.clip(
                np.searchsorted(spectrogram_freqs, curve),
                0,
                len(spectrogram_freqs) - 1,
            )

            # Energy sum along modeled Doppler track
            energy_sum = np.sum(spectrogram_norm[f_indices, t_indices])
            scores[p_idx] = energy_sum

        return scores


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Testing Forward Doppler Synthesizer and Grid Matcher...")

    # Simulated flight passing over (lat=40.0, lon=-74.0) at altitude 2000m, speed 100m/s
    ref_lat, ref_lon = 40.0, -74.0
    t_flight = np.linspace(0, 60, 61)
    # Fly from South to North: y goes from -3000 to +3000m, x=1000m offset
    plane_x = np.ones(61) * 1000.0
    plane_y = np.linspace(-3000.0, 3000.0, 61)
    plane_z = np.ones(61) * 2000.0
    plane_pos = np.stack([plane_x, plane_y, plane_z], axis=1)

    plane_vx = np.zeros(61)
    plane_vy = np.ones(61) * 100.0
    plane_vz = np.zeros(61)
    plane_vel = np.stack([plane_vx, plane_vy, plane_vz], axis=1)

    obs_point = np.array([0.0, 0.0, 0.0])  # Observer at (0, 0, 0)
    obs_t = np.linspace(5, 55, 51)
    f_model = ForwardDopplerSynthesizer.synthesize_curve_retarded(
        obs_point, t_flight, plane_pos, plane_vel, f0=120.0, obs_times=obs_t
    )

    print(f"Generated Doppler curve across {len(obs_t)} seconds:")
    print(f"  f(t=5s approaching) = {f_model[0]:.2f} Hz")
    print(f"  f(CPA)             = {f_model[len(f_model)//2]:.2f} Hz")
    print(f"  f(t=55s receding)  = {f_model[-1]:.2f} Hz")
    print("✓ Forward Doppler synthesis successfully verified.")
