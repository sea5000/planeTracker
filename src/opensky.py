"""OpenSky Network client with OAuth2 authentication and trajectory caching.
"""

from __future__ import annotations
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import requests

logger = logging.getLogger(__name__)


@dataclass
class AircraftState:
    icao24: str
    callsign: Optional[str]
    origin_country: str
    time_position: int
    last_contact: int
    longitude: float
    latitude: float
    baro_altitude_m: Optional[float]
    on_ground: bool
    velocity_mps: Optional[float]
    track_deg: Optional[float]
    vertical_rate_mps: Optional[float]
    geo_altitude_m: Optional[float]
    timestamp: float = field(default_factory=time.time)

    @property
    def altitude_m(self) -> float:
        """Best estimate of geometric altitude above sea level."""
        if self.geo_altitude_m is not None:
            return self.geo_altitude_m
        if self.baro_altitude_m is not None:
            return self.baro_altitude_m
        return 0.0


class OpenSkyClient:
    """Handles OAuth2 token exchange, state polling, and flight track storage."""

    TOKEN_URL = "https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token"
    STATES_URL = "https://opensky-network.org/api/states/all"

    def __init__(self, credentials_path: str = "credentials.json", max_history_seconds: int = 1800):
        self.credentials_path = credentials_path
        self.max_history_seconds = max_history_seconds
        self.client_id: Optional[str] = None
        self.client_secret: Optional[str] = None
        self._access_token: Optional[str] = None
        self._token_expires_at: float = 0.0

        # In-memory history: icao24 -> list of (timestamp, lat, lon, alt_m, velocity_mps, track_deg)
        self.history: Dict[str, List[Tuple[float, float, float, float, float, float]]] = {}
        self._load_credentials()

    def _load_credentials(self) -> None:
        if not os.path.exists(self.credentials_path):
            raise FileNotFoundError(f"OpenSky credentials not found at {self.credentials_path}")

        with open(self.credentials_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.client_id = data.get("clientId")
            self.client_secret = data.get("clientSecret")

        if not self.client_id or not self.client_secret:
            raise ValueError(f"Invalid credentials file {self.credentials_path}: missing clientId or clientSecret")

    def get_token(self) -> str:
        """Fetch or refresh OAuth2 access token."""
        now = time.time()
        if self._access_token and now < self._token_expires_at - 60:
            return self._access_token

        payload = {
            "grant_type": "client_credentials",
            "client_id": self.client_id,
            "client_secret": self.client_secret,
        }
        res = requests.post(self.TOKEN_URL, data=payload, timeout=10)
        res.raise_for_status()
        token_data = res.json()
        self._access_token = token_data["access_token"]
        expires_in = token_data.get("expires_in", 300)
        self._token_expires_at = now + expires_in
        logger.info("OpenSky OAuth2 token refreshed (expires in %ds)", expires_in)
        return self._access_token

    def fetch_states(self, bbox: Optional[Tuple[float, float, float, float]] = None) -> List[AircraftState]:
        """Fetch live aircraft states globally or for a specific bounding box (min_lat, max_lat, min_lon, max_lon)."""
        token = self.get_token()
        headers = {"Authorization": f"Bearer {token}"}
        params = {}
        if bbox:
            min_lat, max_lat, min_lon, max_lon = bbox
            params = {
                "lamin": min_lat,
                "lamax": max_lat,
                "lomin": min_lon,
                "lomax": max_lon,
            }

        res = requests.get(self.STATES_URL, headers=headers, params=params, timeout=15)
        res.raise_for_status()
        data = res.json()
        raw_states = data.get("states") or []
        query_time = data.get("time", time.time())

        active_states: List[AircraftState] = []
        for s in raw_states:
            # OpenSky state vector indices:
            # 0: icao24, 1: callsign, 2: origin_country, 3: time_position, 4: last_contact
            # 5: longitude, 6: latitude, 7: baro_altitude, 8: on_ground, 9: velocity
            # 10: true_track, 11: vertical_rate, 12: sensors, 13: geo_altitude
            lon, lat = s[5], s[6]
            if lon is None or lat is None:
                continue

            state = AircraftState(
                icao24=s[0],
                callsign=(s[1].strip() if s[1] else None),
                origin_country=s[2],
                time_position=s[3] or query_time,
                last_contact=s[4] or query_time,
                longitude=lon,
                latitude=lat,
                baro_altitude_m=s[7],
                on_ground=bool(s[8]),
                velocity_mps=s[9],
                track_deg=s[10],
                vertical_rate_mps=s[11],
                geo_altitude_m=s[13],
                timestamp=query_time,
            )

            # Skip grounded planes (only airborne planes produce Doppler flyovers)
            if not state.on_ground and state.velocity_mps and state.velocity_mps > 20:
                active_states.append(state)
                self._update_history(state)

        self._prune_history(query_time)
        return active_states

    def _update_history(self, state: AircraftState) -> None:
        """Append state point to flight trajectory history."""
        if state.icao24 not in self.history:
            self.history[state.icao24] = []

        self.history[state.icao24].append(
            (
                state.timestamp,
                state.latitude,
                state.longitude,
                state.altitude_m,
                state.velocity_mps or 0.0,
                state.track_deg or 0.0,
            )
        )

    def _prune_history(self, current_time: float) -> None:
        """Remove trajectory points older than max_history_seconds."""
        cutoff = current_time - self.max_history_seconds
        stale_keys = []
        for icao, points in self.history.items():
            fresh = [p for p in points if p[0] >= cutoff]
            if fresh:
                self.history[icao] = fresh
            else:
                stale_keys.append(icao)

        for icao in stale_keys:
            del self.history[icao]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    client = OpenSkyClient()
    print("Fetching active airborne flights...")
    states = client.fetch_states()
    print(f"Retrieved {len(states)} active airborne flights.")
    if states:
        sample = states[0]
        print(f"Sample: {sample.callsign or sample.icao24} ({sample.origin_country}) at "
              f"lat={sample.latitude:.3f}, lon={sample.longitude:.3f}, alt={sample.altitude_m:.1f}m, "
              f"speed={sample.velocity_mps:.1f}m/s")
