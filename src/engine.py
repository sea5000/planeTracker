"""Continuous Geolocation Engine.
Orchestrates live OpenSky flight streaming, audio capture, Doppler detection,
and Bayesian recursive heatmap updates.
"""

from __future__ import annotations
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from src.audio_capture import AudioCaptureStream
from src.dsp_detector import DopplerDetector, DopplerSignature
from src.matcher import GridMatcher, ForwardDopplerSynthesizer, latlon_to_cartesian_meters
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

            # Sleep poll interval
            time.sleep(self.poll_interval_sec)

    def _analysis_loop(self) -> None:
        """Continuous audio processing and Doppler correlation loop."""
        time.sleep(2.0)  # Wait for initial audio buffer fill
        while self._running:
            try:
                # 1. Pull recent audio (last 45 seconds)
                recent_audio = self.audio.get_latest(45.0)
                if len(recent_audio) < 16000 * 10:
                    time.sleep(1.0)
                    continue

                # 2. Run Doppler detection
                sig = self.detector.detect_doppler_candidate(recent_audio)

                with self._lock:
                    self.current_signature = sig
                    flights_snapshot = list(self.active_flights)

                if sig:
                    # Positive Evidence: A Doppler curve is actively occurring
                    self._process_positive_evidence(sig, flights_snapshot)
                else:
                    # Negative Evidence: Silence / no plane heard right now
                    self._process_negative_evidence(flights_snapshot)

            except Exception as e:
                logger.error("Error in analysis loop: %s", e, exc_info=True)

            time.sleep(2.0)

    def _process_positive_evidence(self, sig: DopplerSignature, flights: List[AircraftState]) -> None:
        """Correlate detected Doppler curve against live aircraft trajectories."""
        # Estimated speed window (+/- 35 m/s)
        v_min = max(20.0, sig.estimated_speed_mps - 35.0)
        v_max = sig.estimated_speed_mps + 35.0

        # Find matching candidate flights
        candidate_flights = [
            f for f in flights
            if f.velocity_mps and v_min <= f.velocity_mps <= v_max and f.altitude_m < 12000.0
        ]

        logger.info(
            "Doppler curve detected! f0=%.1fHz, v_est=%.1fm/s, matching %d/%d live flights",
            sig.f0, sig.estimated_speed_mps, len(candidate_flights), len(flights)
        )

        new_points: List[HeatmapPoint] = []
        for flight in candidate_flights[:40]:  # Evaluate top 40 matching flights
            # Candidate points along audible radius (2km - 10km) around aircraft
            r_km = min(12.0, max(2.0, sig.estimated_slant_m / 1000.0))
            # Place candidate ring/swath around plane
            for angle in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                d_lat = (r_km / 111.0) * math.cos(angle)
                d_lon = (r_km / (111.0 * math.cos(math.radians(flight.latitude)))) * math.sin(angle)
                new_points.append(
                    HeatmapPoint(
                        lat=flight.latitude + d_lat,
                        lon=flight.longitude + d_lon,
                        weight=sig.confidence,
                        flight_id=flight.icao24,
                        callsign=flight.callsign,
                    )
                )

        with self._lock:
            # If we already have points, intersect/cluster them
            if self.heatmap and new_points:
                self.heatmap = self._merge_and_prune_heatmap(self.heatmap, new_points)
            else:
                self.heatmap = new_points

            self.status_message = f"Tracking flyover (f0={sig.f0:.0f}Hz, v={sig.estimated_speed_mps:.0f}m/s): {len(self.heatmap)} candidate zones"
            self._update_convergence()

    def _process_negative_evidence(self, flights: List[AircraftState]) -> None:
        """When no plane is heard, penalize candidate points directly under low-altitude flights."""
        with self._lock:
            if not self.heatmap:
                self.status_message = f"Listening... ({len(flights)} active flights monitored globally)"
                return

            # Keep points that are NOT directly under a current loud low-altitude flight (< 3km)
            surviving: List[HeatmapPoint] = []
            for pt in self.heatmap:
                under_flight = False
                for fl in flights:
                    if fl.altitude_m < 3500:  # Low loud flight
                        d_lat = (fl.latitude - pt.lat) * 111.0
                        d_lon = (fl.longitude - pt.lon) * 111.0 * math.cos(math.radians(pt.lat))
                        dist_km = math.sqrt(d_lat * d_lat + d_lon * d_lon)
                        if dist_km < 3.0:
                            under_flight = True
                            break
                if not under_flight:
                    surviving.append(pt)
                else:
                    # Decay weight
                    pt.weight *= 0.7
                    if pt.weight > 0.15:
                        surviving.append(pt)

            self.heatmap = surviving
            self.status_message = f"Continuous listening: {len(self.heatmap)} candidate areas remaining"
            self._update_convergence()

    def _merge_and_prune_heatmap(
        self, existing: List[HeatmapPoint], incoming: List[HeatmapPoint]
    ) -> List[HeatmapPoint]:
        """Spatial clustering and Bayesian intersection of past and incoming candidate points."""
        merged: List[HeatmapPoint] = []
        for inc in incoming:
            # Check proximity to existing points (< 25 km threshold)
            matched = False
            for ex in existing:
                d_lat = (ex.lat - inc.lat) * 111.0
                d_lon = (ex.lon - inc.lon) * 111.0 * math.cos(math.radians(inc.lat))
                dist_km = math.sqrt(d_lat * d_lat + d_lon * d_lon)
                if dist_km < 25.0:
                    # Intersection boost!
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
                # Keep some new candidates with moderate weight
                merged.append(inc)

        # Retain top 150 points by weight
        merged.sort(key=lambda p: p.weight, reverse=True)
        return merged[:150]

    def _update_convergence(self) -> None:
        """Measure how tightly clustered the heatmap candidates are."""
        if not self.heatmap:
            self.convergence_score = 0.0
            return
        lats = [p.lat for p in self.heatmap]
        lons = [p.lon for p in self.heatmap]
        std_lat = float(np.std(lats))
        std_lon = float(np.std(lons))
        spread = math.sqrt(std_lat ** 2 + std_lon ** 2)
        # Low spread => high convergence
        self.convergence_score = max(0.0, min(1.0, 1.0 / (1.0 + spread)))

    def get_state(self) -> dict:
        """Serialize state for Web UI."""
        with self._lock:
            return {
                "status": self.status_message,
                "flight_count": len(self.active_flights),
                "last_flight_poll": self.last_flight_poll,
                "convergence": round(self.convergence_score, 3),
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
