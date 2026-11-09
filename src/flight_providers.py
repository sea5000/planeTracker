"""Unified Flight Data Providers.
Supports multiple global ADS-B data streams: OpenSky Network, Flightradar24, and adsb.fi.
"""

from __future__ import annotations
import logging
import time
from typing import Dict, List, Optional
import requests

from src.opensky import AircraftState, OpenSkyClient

logger = logging.getLogger(__name__)


class FlightRadar24Provider:
    """Fetches live aircraft state vectors from Flightradar24's live feeds."""

    def __init__(self):
        from FlightRadarAPI import FlightRadar24API
        self.fr_api = FlightRadar24API()
        self.zones = self.fr_api.get_zones()

    def fetch_states(self) -> List[AircraftState]:
        """Fetch active airborne flights across primary zones (North America, Europe, Asia)."""
        states: List[AircraftState] = []
        target_zones = ["northamerica", "europe", "asia"]
        now = time.time()

        for z_name in target_zones:
            if z_name not in self.zones:
                continue
            try:
                bounds = self.fr_api.get_bounds(self.zones[z_name])
                flights = self.fr_api.get_flights(bounds=bounds)
                for f in flights:
                    # Skip grounded planes
                    if getattr(f, "on_ground", 0) == 1:
                        continue

                    # Flightradar24 units: altitude in feet, ground speed in knots
                    alt_ft = getattr(f, "altitude", 0) or 0
                    alt_m = alt_ft * 0.3048
                    speed_kts = getattr(f, "ground_speed", 0) or 0
                    speed_mps = speed_kts * 0.514444

                    # Only consider airborne moving aircraft
                    if speed_mps < 20:
                        continue

                    vert_fpm = getattr(f, "vertical_speed", 0) or 0
                    vert_mps = vert_fpm * 0.00508

                    states.append(
                        AircraftState(
                            icao24=str(getattr(f, "icao_24bit", "") or getattr(f, "id", "")),
                            callsign=getattr(f, "callsign", "") or getattr(f, "registration", ""),
                            origin_country="FR24",
                            time_position=int(getattr(f, "time", now) or now),
                            last_contact=int(now),
                            longitude=float(f.longitude),
                            latitude=float(f.latitude),
                            baro_altitude_m=alt_m,
                            on_ground=False,
                            velocity_mps=speed_mps,
                            track_deg=float(getattr(f, "heading", 0) or 0),
                            vertical_rate_mps=vert_mps,
                            geo_altitude_m=alt_m,
                            timestamp=now,
                        )
                    )
            except Exception as e:
                logger.warning("FR24 fetch for zone %s failed: %s", z_name, e)

        logger.info("Flightradar24 fetched %d active airborne flights", len(states))
        return states


class AdsbFiProvider:
    """Fetches live aircraft state vectors from adsb.fi open community receivers."""

    def __init__(self, lat: float = 40.0, lon: float = -74.0, dist_nm: int = 250):
        self.lat = lat
        self.lon = lon
        self.dist_nm = dist_nm

    def fetch_states(self) -> List[AircraftState]:
        """Fetch active flights from adsb.fi."""
        states: List[AircraftState] = []
        now = time.time()
        # Sample across major hub regions (US East, US West, Europe Central)
        probe_centers = [
            (40.7, -74.0),   # New York / US Northeast
            (34.0, -118.2),  # Los Angeles / US West
            (50.1, 8.6),     # Frankfurt / Central Europe
            (51.5, -0.1),    # London / UK
        ]

        seen_hex = set()
        for c_lat, c_lon in probe_centers:
            url = f"https://opendata.adsb.fi/api/v2/lat/{c_lat}/lon/{c_lon}/dist/250"
            try:
                res = requests.get(url, timeout=6)
                if res.status_code == 200:
                    data = res.json()
                    aircraft_list = data.get("aircraft", [])
                    for ac in aircraft_list:
                        hex_id = ac.get("hex")
                        if not hex_id or hex_id in seen_hex:
                            continue
                        seen_hex.add(hex_id)

                        lat = ac.get("lat")
                        lon = ac.get("lon")
                        if lat is None or lon is None:
                            continue

                        speed_kts = ac.get("gs") or 0.0
                        speed_mps = speed_kts * 0.514444
                        if speed_mps < 20:
                            continue

                        # Altitude in feet
                        alt_ft = ac.get("alt_geom") or ac.get("alt_baro") or 0.0
                        if isinstance(alt_ft, str):
                            continue
                        alt_m = alt_ft * 0.3048

                        states.append(
                            AircraftState(
                                icao24=hex_id,
                                callsign=(ac.get("flight") or ac.get("r") or "").strip(),
                                origin_country=ac.get("desc") or "adsb.fi",
                                time_position=int(now),
                                last_contact=int(now),
                                longitude=float(lon),
                                latitude=float(lat),
                                baro_altitude_m=alt_m,
                                on_ground=False,
                                velocity_mps=speed_mps,
                                track_deg=float(ac.get("track") or 0.0),
                                vertical_rate_mps=float((ac.get("geom_rate") or 0.0) * 0.00508),
                                geo_altitude_m=alt_m,
                                timestamp=now,
                            )
                        )
            except Exception as e:
                logger.debug("adsb.fi probe (%.1f, %.1f) failed: %s", c_lat, c_lon, e)

        logger.info("adsb.fi fetched %d active aircraft", len(states))
        return states
