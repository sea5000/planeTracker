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
    """Fetches live aircraft state vectors directly from Flightradar24's live feeds with rate control."""

    FEED_URL = "https://data-cloud.flightradar24.com/zones/fcgi/feed.js"
    HEADERS = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:130.0) Gecko/20100101 Firefox/130.0",
        "Accept": "application/json",
        "Referer": "https://www.flightradar24.com/",
    }

    # Primary coverage zones (lat_max, lat_min, lon_min, lon_max)
    ZONES = {
        "North America": "70,15,-165,-55",
        "Europe": "70,30,-25,45",
    }

    def __init__(self):
        self._last_zone_idx = 0

    def fetch_states(self) -> List[AircraftState]:
        """Fetch active airborne flights across coverage zones."""
        states: List[AircraftState] = []
        now = time.time()
        seen_keys = set()

        for name, bounds in self.ZONES.items():
            params = {
                "bounds": bounds,
                "faa": "1",
                "satellite": "1",
                "mlat": "1",
                "flarm": "1",
                "adsb": "1",
                "gnd": "0",
                "air": "1",
                "vehicles": "0",
                "estimated": "1",
            }
            try:
                res = requests.get(self.FEED_URL, params=params, headers=self.HEADERS, timeout=6)
                if res.status_code == 200:
                    data = res.json()
                    for k, v in data.items():
                        if not isinstance(v, list) or len(v) < 13:
                            continue
                        if k in seen_keys:
                            continue
                        seen_keys.add(k)

                        # FR24 array format:
                        # 0: hex/modeS, 1: lat, 2: lon, 3: track, 4: alt_ft, 5: speed_kts,
                        # 6: squawk, 7: radar_id, 8: model, 9: reg, 10: time,
                        # 11: origin, 12: dest, 13: flight/callsign
                        lat, lon = v[1], v[2]
                        if lat is None or lon is None:
                            continue

                        alt_ft = v[4] or 0
                        alt_m = alt_ft * 0.3048
                        speed_kts = v[5] or 0
                        speed_mps = speed_kts * 0.514444

                        if speed_mps < 18:
                            continue

                        callsign = v[13] or v[9] or v[8] or k
                        model_type = v[8] or ""

                        states.append(
                            AircraftState(
                                icao24=str(k),
                                callsign=str(callsign).strip(),
                                origin_country=model_type or "FR24",
                                time_position=int(v[10] or now),
                                last_contact=int(now),
                                longitude=float(lon),
                                latitude=float(lat),
                                baro_altitude_m=alt_m,
                                on_ground=False,
                                velocity_mps=speed_mps,
                                track_deg=float(v[3] or 0.0),
                                vertical_rate_mps=0.0,
                                geo_altitude_m=alt_m,
                                timestamp=now,
                            )
                        )
                time.sleep(0.2)
            except Exception as e:
                logger.warning("FR24 fetch for %s failed: %s", name, e)

        logger.info("Flightradar24 fetched %d active airborne flights", len(states))
        return states


class AdsbFiProvider:
    """Fetches live aircraft state vectors from adsb.fi open community receivers."""

    def __init__(self):
        pass

    def fetch_states(self) -> List[AircraftState]:
        """Fetch active flights from adsb.fi across major regions."""
        states: List[AircraftState] = []
        now = time.time()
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
                        if speed_mps < 18:
                            continue

                        alt_ft = ac.get("alt_geom") or ac.get("alt_baro") or 0.0
                        if isinstance(alt_ft, str):
                            continue
                        alt_m = alt_ft * 0.3048

                        desc = ac.get("desc") or ac.get("t") or "adsb.fi"
                        callsign = ac.get("flight") or ac.get("r") or hex_id

                        states.append(
                            AircraftState(
                                icao24=hex_id,
                                callsign=str(callsign).strip(),
                                origin_country=str(desc),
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
