"""Digital Elevation Model (DEM) Provider.
Provides terrain elevation above mean sea level for slant-range calculations,
with local persistent caching and graceful fallback.
"""

from __future__ import annotations
import json
import logging
import os
import sqlite3
from typing import Dict, List, Optional, Tuple
import requests

logger = logging.getLogger(__name__)


class DEMProvider:
    """Manages ground elevation queries with a local SQLite cache."""

    ELEVATION_API = "https://api.open-elevation.com/api/v1/lookup"

    def __init__(self, db_path: str = "cache/elevation_cache.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS elevation (
                    lat_key REAL,
                    lon_key REAL,
                    elevation_m REAL,
                    PRIMARY KEY (lat_key, lon_key)
                )
                """
            )
            conn.commit()

    def _round_coord(self, val: float, precision: int = 2) -> float:
        """Round to ~1km resolution (0.01 degrees ~ 1.1km)."""
        return round(val, precision)

    def get_elevation(self, lat: float, lon: float) -> float:
        """Get ground elevation in meters for a single coordinate."""
        results = self.get_elevations([(lat, lon)])
        return results[0]

    def get_elevations(self, coords: List[Tuple[float, float]]) -> List[float]:
        """Batch query elevations for multiple (lat, lon) coordinates."""
        if not coords:
            return []

        elevations: List[Optional[float]] = [None] * len(coords)
        missing_indices: List[int] = []
        rounded_keys = [
            (self._round_coord(lat), self._round_coord(lon)) for lat, lon in coords
        ]

        # 1. Query local cache
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            for idx, (rk_lat, rk_lon) in enumerate(rounded_keys):
                cursor.execute(
                    "SELECT elevation_m FROM elevation WHERE lat_key = ? AND lon_key = ?",
                    (rk_lat, rk_lon),
                )
                row = cursor.fetchone()
                if row is not None:
                    elevations[idx] = float(row[0])
                else:
                    missing_indices.append(idx)

        # 2. Fetch missing from public elevation API if needed
        if missing_indices:
            # Chunk into requests of at most 100 points
            chunk_size = 50
            for i in range(0, len(missing_indices), chunk_size):
                chunk_idx = missing_indices[i : i + chunk_size]
                locations = [
                    {"latitude": rounded_keys[idx][0], "longitude": rounded_keys[idx][1]}
                    for idx in chunk_idx
                ]
                try:
                    res = requests.post(
                        self.ELEVATION_API,
                        headers={"Accept": "application/json", "Content-Type": "application/json"},
                        json={"locations": locations},
                        timeout=5,
                    )
                    if res.status_code == 200:
                        data = res.json()
                        results = data.get("results", [])
                        with sqlite3.connect(self.db_path) as conn:
                            for idx, item in zip(chunk_idx, results):
                                elev = float(item.get("elevation", 0.0))
                                elevations[idx] = elev
                                conn.execute(
                                    "INSERT OR REPLACE INTO elevation (lat_key, lon_key, elevation_m) VALUES (?, ?, ?)",
                                    (rounded_keys[idx][0], rounded_keys[idx][1], elev),
                                )
                            conn.commit()
                except Exception as e:
                    logger.debug("Public DEM API fetch failed (using fallback 0.0m): %s", e)
                    for idx in chunk_idx:
                        if elevations[idx] is None:
                            elevations[idx] = 0.0

        # Fill any remaining None with sea level baseline (0.0)
        return [e if e is not None else 0.0 for e in elevations]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    dem = DEMProvider()
    print("Testing DEM elevation query...")
    # Test Mt. Everest (should be ~8800m) and New York City (~10m)
    test_pts = [(27.9881, 86.9250), (40.7128, -74.0060)]
    elevs = dem.get_elevations(test_pts)
    print(f"Mt. Everest elevation: {elevs[0]:.1f}m")
    print(f"New York City elevation: {elevs[1]:.1f}m")
