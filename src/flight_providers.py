"""Unified Flight Data Providers.
Supports multiple global ADS-B data streams: OpenSky Network, Flightradar24, and adsb.fi.
"""

from __future__ import annotations
import logging
import time
from concurrent.futures import ThreadPoolExecutor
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
    """Fetches live aircraft state vectors from adsb.fi open community receivers across wide geographical coverage."""

    REGIONS = [
        # North America
        (40.7, -74.0),   # New York / Northeast
        (33.7, -84.4),   # Atlanta / Southeast
        (41.8, -87.6),   # Chicago / Midwest
        (32.8, -96.8),   # Dallas / South Central
        (39.7, -104.9),  # Denver / Rockies
        (34.0, -118.2),  # Los Angeles / Southwest
        (37.7, -122.4),  # San Francisco / Northern California
        (47.6, -122.3),  # Seattle / Pacific Northwest
        (25.8, -80.2),   # Miami / Florida
        (43.6, -79.4),   # Toronto / Canada East
        (29.9, -95.3),   # Houston / Gulf Coast
        (45.5, -73.6),   # Montreal / Eastern Canada
        # Europe & Global Hubs
        (51.5, -0.1),    # London / UK
        (48.8, 2.3),     # Paris / France
        (50.1, 8.6),     # Frankfurt / Germany
        (41.9, 12.5),    # Rome / Italy
        (40.4, -3.7),    # Madrid / Spain
        (52.3, 4.9),     # Amsterdam / Benelux
        (55.7, 12.5),    # Copenhagen / Scandinavia
        (52.2, 21.0),    # Warsaw / Central-East Europe
        (37.9, 23.7),    # Athens / Mediterranean
        (-33.8, 151.2),  # Sydney / Australia
    ]

    HEADERS = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:130.0) Gecko/20100101 Firefox/130.0",
        "Accept": "application/json",
    }

    def _fetch_sector(self, center: tuple) -> List[dict]:
        lat, lon = center
        url = f"https://opendata.adsb.fi/api/v3/lat/{lat}/lon/{lon}/dist/250"
        try:
            r = requests.get(url, headers=self.HEADERS, timeout=4)
            if r.status_code == 200:
                data = r.json()
                return data.get("ac") or data.get("aircraft") or []
        except Exception:
            pass
        return []

    def fetch_states(self) -> List[AircraftState]:
        """Fetch active flights from adsb.fi in parallel across all key regions."""
        states: List[AircraftState] = []
        now = time.time()
        seen_hex = set()

        # 1. Parallel fetch across all regions
        with ThreadPoolExecutor(max_workers=8) as executor:
            sector_results = list(executor.map(self._fetch_sector, self.REGIONS))

        for aircraft_list in sector_results:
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

        # 2. Fetch military flights worldwide
        try:
            r = requests.get("https://opendata.adsb.fi/api/v2/mil", headers=self.HEADERS, timeout=4)
            if r.status_code == 200:
                mil_list = r.json().get("ac") or r.json().get("aircraft") or []
                for ac in mil_list:
                    hex_id = ac.get("hex")
                    if not hex_id or hex_id in seen_hex:
                        continue
                    seen_hex.add(hex_id)

                    lat, lon = ac.get("lat"), ac.get("lon")
                    if lat is None or lon is None:
                        continue

                    speed_kts = ac.get("gs") or 0.0
                    speed_mps = speed_kts * 0.514444
                    if speed_mps < 18:
                        continue

                    alt_ft = ac.get("alt_geom") or ac.get("alt_baro") or 0.0
                    alt_m = (alt_ft * 0.3048) if isinstance(alt_ft, (int, float)) else 0.0

                    callsign = ac.get("flight") or ac.get("r") or hex_id
                    desc = ac.get("desc") or ac.get("t") or "MIL"

                    states.append(
                        AircraftState(
                            icao24=hex_id,
                            callsign=str(callsign).strip(),
                            origin_country=f"Military ({desc})",
                            time_position=int(now),
                            last_contact=int(now),
                            longitude=float(lon),
                            latitude=float(lat),
                            baro_altitude_m=alt_m,
                            on_ground=False,
                            velocity_mps=speed_mps,
                            track_deg=float(ac.get("track") or 0.0),
                            vertical_rate_mps=0.0,
                            geo_altitude_m=alt_m,
                            timestamp=now,
                        )
                    )
        except Exception as e:
            logger.debug("Military fetch failed: %s", e)

        logger.info("adsb.fi fetched %d active aircraft across all sectors", len(states))
        return states
