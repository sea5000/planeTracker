"""Continuous Geolocation Engine.
Orchestrates live OpenSky flight streaming, audio capture, Doppler detection,
DEM terrain elevations, and Bayesian recursive heatmap updates.
"""

from __future__ import annotations
import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from src.audio_capture import AudioCaptureStream
from src.dem import DEMProvider
from src.dsp_detector import DopplerDetector, DopplerSignature
from src.matcher import GridMatcher, ForwardDopplerSynthesizer
from src.opensky import AircraftState, OpenSkyClient

logger = logging.getLogger(__name__)


@dataclass
class HeatmapPoint:
    lat: float
    lon: float
    weight: float
    flight_id: str
    callsign: Optional[str] = None


class TrackerEngine:
    """Core real-time locator engine running background flight polling and audio correlation."""

    def __init__(
        self,
        credentials_path: str = "credentials.json",
        audio_source: str = "default",
        audio_file: Optional[str] = None,
        poll_interval_sec: float = 10.0,
    ):
        self.opensky = OpenSkyClient(credentials_path=credentials_path)
        self.audio = AudioCaptureStream(source=audio_source, file_path=audio_file)
        self.detector = DopplerDetector()
        self.dem = DEMProvider()
        self.poll_interval_sec = poll_interval_sec

        self._running = False
        self._lock = threading.Lock()

        # Engine state
        self.active_flights: List[AircraftState] = []
        self.last_flight_poll: float = 0.0
        self.current_signature: Optional[DopplerSignature] = None
        self.heatmap: List[HeatmapPoint] = []
        self.convergence_score: float = 0.0
        self.status_message: str = "Initializing..."
        self.active_source_id: str = f"file:{audio_file}" if audio_file else audio_source

        # Worker threads
        self._flight_thread: Optional[threading.Thread] = None
        self._analysis_thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start all background collection and analysis workers."""
        if self._running:
            return
        self._running = True
        self.audio.start()

        self._flight_thread = threading.Thread(target=self._flight_poll_loop, daemon=True, name="FlightPoller")
        self._flight_thread.start()

        self._analysis_thread = threading.Thread(target=self._analysis_loop, daemon=True, name="AudioAnalyzer")
        self._analysis_thread.start()
        logger.info("TrackerEngine workers started")

    def stop(self) -> None:
        """Stop all workers."""
        self._running = False
        self.audio.stop()
        if self._flight_thread:
            self._flight_thread.join(timeout=2.0)
        if self._analysis_thread:
            self._analysis_thread.join(timeout=2.0)
        logger.info("TrackerEngine stopped")

    def get_devices(self) -> List[Dict[str, str]]:
        """Return available audio capture sources and test clips."""
        return AudioCaptureStream.list_devices()

    def set_audio_source(self, source_id: str) -> None:
        """Switch audio input source dynamically from Web UI."""
        with self._lock:
            self.active_source_id = source_id
            self.status_message = f"Switching audio source to {source_id}..."
        self.audio.switch_source(source_id)

    def _flight_poll_loop(self) -> None:
        """Background loop refreshing global ADS-B aircraft positions."""
        while self._running:
            try:
                states = self.opensky.fetch_states()
                with self._lock:
                    self.active_flights = states
                    self.last_flight_poll = time.time()
                logger.info("Updated %d active flights from OpenSky", len(states))
            except Exception as e:
                logger.warning("OpenSky fetch failed: %s", e)
                with self._lock:
                    self.status_message = f"ADS-B Warning: {e}"

            time.sleep(self.poll_interval_sec)

    def _analysis_loop(self) -> None:
        """Continuous audio processing and Doppler correlation loop."""
        time.sleep(2.0)
        while self._running:
            try:
                recent_audio = self.audio.get_latest(45.0)
                if len(recent_audio) < 16000 * 10:
                    time.sleep(1.0)
                    continue

                sig = self.detector.detect_doppler_candidate(recent_audio)

                with self._lock:
                    self.current_signature = sig
                    flights_snapshot = list(self.active_flights)

                if sig:
                    self._process_positive_evidence(sig, flights_snapshot)
                else:
                    self._process_negative_evidence(flights_snapshot)

            except Exception as e:
                logger.error("Error in analysis loop: %s", e, exc_info=True)

            time.sleep(2.0)

    def _process_positive_evidence(self, sig: DopplerSignature, flights: List[AircraftState]) -> None:
        """Correlate detected Doppler curve against live aircraft trajectories with DEM elevations."""
        v_min = max(25.0, sig.estimated_speed_mps - 35.0)
        v_max = sig.estimated_speed_mps + 35.0

        candidate_flights = [
            f for f in flights
            if f.velocity_mps and v_min <= f.velocity_mps <= v_max and f.altitude_m < 12000.0
        ]

        logger.info(
            "Doppler flyover detected! f0=%.1fHz, v_est=%.1fm/s (matching %d/%d flights)",
            sig.f0, sig.estimated_speed_mps, len(candidate_flights), len(flights)
        )

        new_points: List[HeatmapPoint] = []
        for flight in candidate_flights[:50]:
            # Generate candidate radius points
            r_km = min(12.0, max(1.5, sig.estimated_slant_m / 1000.0))
            candidate_coords = []
            for angle in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                d_lat = (r_km / 111.0) * math.cos(angle)
                d_lon = (r_km / (111.0 * math.cos(math.radians(flight.latitude)))) * math.sin(angle)
                candidate_coords.append((flight.latitude + d_lat, flight.longitude + d_lon))

            # Query ground elevation via DEM
            elevations = self.dem.get_elevations(candidate_coords)

            for (c_lat, c_lon), ground_alt in zip(candidate_coords, elevations):
                # Slant distance adjustment: plane altitude minus ground elevation
                true_height = max(50.0, flight.altitude_m - ground_alt)
                if true_height < 15000.0:
                    new_points.append(
                        HeatmapPoint(
                            lat=c_lat,
                            lon=c_lon,
                            weight=sig.confidence,
                            flight_id=flight.icao24,
                            callsign=flight.callsign,
                        )
                    )

        with self._lock:
            if self.heatmap and new_points:
                self.heatmap = self._merge_and_prune_heatmap(self.heatmap, new_points)
            else:
                self.heatmap = new_points

            self.status_message = f"Flyover tracked ({sig.f0:.0f}Hz, {sig.estimated_speed_mps:.0f}m/s): {len(self.heatmap)} candidate zones"
            self._update_convergence()

    def _process_negative_evidence(self, flights: List[AircraftState]) -> None:
        """When no plane is heard, penalize candidate points directly under low-altitude flights."""
        with self._lock:
            if not self.heatmap:
                self.status_message = f"Listening... ({len(flights)} active flights monitored globally)"
                return

            surviving: List[HeatmapPoint] = []
            for pt in self.heatmap:
                under_flight = False
                for fl in flights:
                    if fl.altitude_m < 3500:
                        d_lat = (fl.latitude - pt.lat) * 111.0
                        d_lon = (fl.longitude - pt.lon) * 111.0 * math.cos(math.radians(pt.lat))
                        dist_km = math.sqrt(d_lat * d_lat + d_lon * d_lon)
                        if dist_km < 3.0:
                            under_flight = True
                            break
                if not under_flight:
                    surviving.append(pt)
                else:
                    pt.weight *= 0.7
                    if pt.weight > 0.15:
                        surviving.append(pt)

            self.heatmap = surviving
            self.status_message = f"Continuous listening: {len(self.heatmap)} candidate areas remaining"
            self._update_convergence()

    def _merge_and_prune_heatmap(
        self, existing: List[HeatmapPoint], incoming: List[HeatmapPoint]
    ) -> List[HeatmapPoint]:
        merged: List[HeatmapPoint] = []
        for inc in incoming:
            matched = False
            for ex in existing:
                d_lat = (ex.lat - inc.lat) * 111.0
                d_lon = (ex.lon - inc.lon) * 111.0 * math.cos(math.radians(inc.lat))
                dist_km = math.sqrt(d_lat * d_lat + d_lon * d_lon)
                if dist_km < 25.0:
                    merged.append(
                        HeatmapPoint(
                            lat=(ex.lat + inc.lat) / 2.0,
                            lon=(ex.lon + inc.lon) / 2.0,
                            weight=min(1.0, ex.weight + inc.weight),
                            flight_id=inc.flight_id,
                            callsign=inc.callsign or ex.callsign,
                        )
                    )
                    matched = True
                    break
            if not matched:
                merged.append(inc)

        merged.sort(key=lambda p: p.weight, reverse=True)
        return merged[:150]

    def _update_convergence(self) -> None:
        if not self.heatmap:
            self.convergence_score = 0.0
            return
        lats = [p.lat for p in self.heatmap]
        lons = [p.lon for p in self.heatmap]
        std_lat = float(np.std(lats))
        std_lon = float(np.std(lons))
        spread = math.sqrt(std_lat ** 2 + std_lon ** 2)
        self.convergence_score = max(0.0, min(1.0, 1.0 / (1.0 + spread)))

    def get_state(self) -> dict:
        with self._lock:
            return {
                "status": self.status_message,
                "flight_count": len(self.active_flights),
                "last_flight_poll": self.last_flight_poll,
                "convergence": round(self.convergence_score, 3),
                "active_source": self.active_source_id,
                "doppler_active": self.current_signature is not None,
                "signature": (
                    {
                        "f0": round(self.current_signature.f0, 1),
                        "v_est": round(self.current_signature.estimated_speed_mps, 1),
                        "slope": round(self.current_signature.slope_cpa, 2),
                        "confidence": round(self.current_signature.confidence, 2),
                    }
                    if self.current_signature
                    else None
                ),
                "heatmap": [
                    {
                        "lat": round(p.lat, 4),
                        "lon": round(p.lon, 4),
                        "weight": round(p.weight, 2),
                        "flight_id": p.flight_id,
                        "callsign": p.callsign,
                    }
                    for p in self.heatmap
                ],
            }
