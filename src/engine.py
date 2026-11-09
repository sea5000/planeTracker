"""Continuous Geolocation Engine.
Orchestrates multi-source live ADS-B flight feeds (OpenSky, Flightradar24, adsb.fi),
audio capture, Doppler detection, DEM terrain elevations, and Bayesian recursive heatmap updates.
"""

from __future__ import annotations
import base64
import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import ndimage

from src.audio_capture import AudioCaptureStream
from src.dem import DEMProvider
from src.dsp_detector import DopplerDetector, DopplerSignature
from src.flight_providers import FlightRadar24Provider, AdsbFiProvider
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
        flight_source: str = "opensky",
        poll_interval_sec: float = 10.0,
    ):
        self.opensky = OpenSkyClient(credentials_path=credentials_path)
        self.fr_provider = FlightRadar24Provider()
        self.adsb_provider = AdsbFiProvider()
        self.flight_source = flight_source

        self.audio = AudioCaptureStream(source=audio_source, file_path=audio_file)
        self.detector = DopplerDetector()
        self.dem = DEMProvider()
        self.poll_interval_sec = poll_interval_sec

        self._running = False
        self._paused = False
        self._lock = threading.Lock()

        # Engine state
        self.active_flights: List[AircraftState] = []
        self.last_flight_poll: float = 0.0
        self.current_signature: Optional[DopplerSignature] = None
        self.heatmap: List[HeatmapPoint] = []
        self.convergence_score: float = 0.0
        self.status_message: str = "Initializing engine..."
        self.active_source_id: str = f"file:{audio_file}" if audio_file else audio_source

        # Spectrogram thumbnail for UI waterfall
        self.waterfall_b64: str = ""
        self.waterfall_freq_range: Tuple[float, float] = self.detector.freq_range
        self.freq_zoom_mode: str = "aviation"
        self.sensitivity_level: str = "high"
        self.curve_points: List[Tuple[float, float]] = []

        # Worker threads
        self._flight_thread: Optional[threading.Thread] = None
        self._analysis_thread: Optional[threading.Thread] = None
        self._last_log_time: float = 0.0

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

    def get_flight_sources(self) -> List[Dict[str, str]]:
        """Return available live ADS-B flight feeds."""
        return [
            {"id": "opensky", "name": "OpenSky Network (Authenticated OAuth2)"},
            {"id": "flightradar24", "name": "Flightradar24 (Global Live Feed)"},
            {"id": "adsb_fi", "name": "adsb.fi (Unfiltered Open Community ADS-B)"},
        ]

    def set_flight_source(self, source_id: str) -> None:
        """Switch active ADS-B flight data source and immediately refresh flights."""
        with self._lock:
            self.flight_source = source_id
            self.status_message = f"Switching flight feed to {source_id}..."
        print(f"\n📡 [Flight Feed] Switched ADS-B source to: {source_id}\n", flush=True)

        # Trigger immediate background fetch
        def _fetch_now():
            try:
                states: List[AircraftState] = []
                if source_id == "flightradar24":
                    states = self.fr_provider.fetch_states()
                elif source_id == "adsb_fi":
                    states = self.adsb_provider.fetch_states()
                else:
                    states = self.opensky.fetch_states()

                with self._lock:
                    self.active_flights = states
                    self.last_flight_poll = time.time()
                    self.status_message = f"Active feed: {source_id} ({len(states)} flights)"
            except Exception as e:
                logger.warning("Immediate flight fetch failed: %s", e)

        threading.Thread(target=_fetch_now, daemon=True).start()

    def pause(self) -> None:
        """Pause audio analysis and continuous heatmap updates."""
        with self._lock:
            self._paused = True
            self.status_message = "Paused. Analysis frozen."
        print("\n⏸️  [Control] Engine paused.\n", flush=True)

    def resume(self) -> None:
        """Resume audio analysis and continuous scanning."""
        with self._lock:
            self._paused = False
            self.status_message = "Scanning active..."
        print("\n▶️  [Control] Engine resumed scanning.\n", flush=True)

    def reset(self) -> None:
        """Reset accumulated candidate heatmap, convergence, and clear audio history."""
        with self._lock:
            self.heatmap = []
            self.convergence_score = 0.0
            self.current_signature = None
            self.curve_points = []
            self.status_message = "State reset. Starting fresh scan..."
        self.audio.buffer = self.audio.buffer.__class__(self.audio.buffer.capacity)
        if self.active_source_id.startswith("file:"):
            self.audio.switch_source(self.active_source_id)
        print("\n🔄 [Control] Heatmap & state reset to zero.\n", flush=True)

    def set_audio_source(self, source_id: str) -> None:
        """Switch audio input source dynamically from Web UI."""
        with self._lock:
            self.active_source_id = source_id
            self.status_message = f"Audio source set to {source_id}"
            self.current_signature = None
            self.curve_points = []
        self.audio.switch_source(source_id)
        print(f"\n🔄 [Audio Ingest] Switched input source to: {source_id}\n", flush=True)

    def set_freq_zoom(self, zoom_mode: str) -> Tuple[float, float]:
        """Adjust waterfall frequency zoom band (aviation: 70-500Hz, wide: 70-1000Hz, bass: 60-260Hz)."""
        with self._lock:
            self.freq_zoom_mode = zoom_mode
            if zoom_mode == "wide":
                self.detector.freq_range = (70.0, 1000.0)
            elif zoom_mode == "bass":
                self.detector.freq_range = (60.0, 260.0)
            else:  # "aviation" (default)
                self.detector.freq_range = (70.0, 500.0)
            self.waterfall_freq_range = self.detector.freq_range
            self.current_signature = None
        print(f"\n🔍 [Waterfall Zoom] Band set to {zoom_mode} ({self.detector.freq_range[0]:.0f} - {self.detector.freq_range[1]:.0f} Hz)\n", flush=True)
        return self.detector.freq_range

    def set_sensitivity(self, level: str) -> str:
        """Set acoustic detection sensitivity (ultra: 0.6dB, high: 1.0dB, normal: 2.2dB)."""
        with self._lock:
            self.sensitivity_level = level
            self.detector.set_sensitivity(level)
            self.status_message = f"Sensitivity: {level.upper()} (Threshold: {self.detector.min_snr_db:.1f} dB)"
        print(f"\n🎛️  [Sensitivity] Switched detection sensitivity to: {level.upper()} ({self.detector.min_snr_db:.1f} dB min SNR)\n", flush=True)
        return level

    def _flight_poll_loop(self) -> None:
        """Background loop refreshing global ADS-B aircraft positions."""
        while self._running:
            try:
                states: List[AircraftState] = []
                current_src = self.flight_source

                if current_src == "flightradar24":
                    states = self.fr_provider.fetch_states()
                elif current_src == "adsb_fi":
                    states = self.adsb_provider.fetch_states()
                else:
                    states = self.opensky.fetch_states()

                with self._lock:
                    self.active_flights = states
                    self.last_flight_poll = time.time()

                logger.info(
                    "ADS-B [%s]: %d active flights (OpenSky Quota: %d/%d)",
                    current_src,
                    len(states),
                    self.opensky.rate_limit_remaining,
                    self.opensky.rate_limit_total,
                )
            except Exception as e:
                logger.warning("Flight fetch [%s] failed: %s", self.flight_source, e)
                with self._lock:
                    self.status_message = f"ADS-B [{self.flight_source}] Warning: {e}"

            time.sleep(self.poll_interval_sec)

    def _analysis_loop(self) -> None:
        """Continuous audio processing and Doppler correlation loop."""
        time.sleep(2.0)
        while self._running:
            try:
                if self._paused:
                    time.sleep(0.5)
                    continue

                recent_audio = self.audio.get_latest(45.0)
                if len(recent_audio) > 0:
                    rms = float(np.sqrt(np.mean(recent_audio ** 2)))
                    peak = float(np.max(np.abs(recent_audio)))
                    self.audio.current_rms = rms
                    self.audio.current_peak = peak
                else:
                    rms = self.audio.current_rms
                    peak = self.audio.current_peak

                now = time.time()
                if now - self._last_log_time >= 5.0:
                    self._last_log_time = now
                    source_desc = self.active_source_id
                    print(
                        f"🎙️  [Audio Ingest] Source: {source_desc} | RMS Level: {rms:.4f} (Peak: {peak:.3f}) | Buffer: {len(recent_audio)/16000:.1f}s | ADS-B: {self.flight_source}",
                        flush=True,
                    )
                    if rms < 0.0003 and not self.active_source_id.startswith("file:"):
                        print(
                            "    ⚠️ WARNING: Near-zero audio detected! If using a headset/USB mic, select it from the web UI dropdown.",
                            flush=True,
                        )

                if len(recent_audio) < 16000 * 8:
                    time.sleep(1.0)
                    continue

                freqs, times, clean_spec = self.detector.compute_spectrogram(recent_audio)
                if clean_spec.size > 0:
                    self._update_waterfall_thumbnail(clean_spec, freqs, times)

                sig = self.detector.detect_doppler_candidate(recent_audio)

                with self._lock:
                    self.current_signature = sig
                    flights_snapshot = list(self.active_flights)

                if sig:
                    print(
                        f"\n🎯 [DOPPLER DETECTED] Flyover at t={sig.t_cpa_rel:.1f}s | f0={sig.f0:.1f}Hz | Speed={sig.estimated_speed_mps:.1f}m/s ({sig.estimated_speed_mps*1.94384:.0f} kts) | Slant={sig.estimated_slant_m:.0f}m",
                        flush=True,
                    )
                    self._process_positive_evidence(sig, flights_snapshot)
                else:
                    self._process_negative_evidence(flights_snapshot)

            except Exception as e:
                logger.error("Error in analysis loop: %s", e, exc_info=True)

            time.sleep(1.5)

    def _update_waterfall_thumbnail(self, clean_spec: np.ndarray, freqs: np.ndarray, times: np.ndarray) -> None:
        try:
            # Increased sampling waterfall: 128 frequency bins x 256 time steps
            target_shape = (128, 256)
            zoom_factors = (target_shape[0] / clean_spec.shape[0], target_shape[1] / clean_spec.shape[1])
            resampled = ndimage.zoom(clean_spec, zoom_factors, order=1)
            max_val = max(1.0, float(np.percentile(resampled, 99)))
            u8 = np.clip(resampled / max_val * 255.0, 0, 255).astype(np.uint8)
            b64 = base64.b64encode(u8.tobytes()).decode("ascii")

            with self._lock:
                self.waterfall_b64 = b64
                if len(freqs) > 0:
                    self.waterfall_freq_range = (float(freqs[0]), float(freqs[-1]))
        except Exception:
            pass

    def _process_positive_evidence(self, sig: DopplerSignature, flights: List[AircraftState]) -> None:
        v_min = max(20.0, sig.estimated_speed_mps - 45.0)
        v_max = sig.estimated_speed_mps + 45.0

        candidate_flights = [
            f for f in flights
            if f.velocity_mps and v_min <= f.velocity_mps <= v_max and f.altitude_m < 13500.0
        ]

        new_points: List[HeatmapPoint] = []
        for flight in candidate_flights[:60]:
            track_rad = math.radians(flight.track_deg or 0.0)
            cos_lat = math.cos(math.radians(flight.latitude))
            if abs(cos_lat) < 1e-4:
                continue

            # Query elevation underneath flight to estimate true AGL height
            elevations = self.dem.get_elevations([(flight.latitude, flight.longitude)])
            ground_alt = elevations[0] if elevations else 0.0
            height_agl = max(50.0, flight.altitude_m - ground_alt)

            # Ground offset perpendicular to flight path at CPA: d_ground = sqrt(d_slant^2 - h_agl^2)
            slant_m = max(height_agl, min(15000.0, sig.estimated_slant_m))
            d_ground_m = math.sqrt(max(0.0, slant_m ** 2 - height_agl ** 2))
            d_ground_km = d_ground_m / 1000.0

            # Bilateral normal ground positions (Port, Starboard, and Directly Underneath)
            candidate_coords = []
            for side_sign in [-1.0, 1.0, 0.0]:
                bearing = track_rad + (side_sign * (math.pi / 2.0))
                dist_km = d_ground_km if side_sign != 0 else 0.0
                d_lat = (dist_km / 111.0) * math.cos(bearing)
                d_lon = (dist_km / (111.0 * cos_lat)) * math.sin(bearing)
                candidate_coords.append((flight.latitude + d_lat, flight.longitude + d_lon))

            for c_lat, c_lon in candidate_coords:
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

            self.status_message = f"Flyover tracked ({sig.f0:.0f}Hz, {sig.estimated_speed_mps:.0f}m/s): {len(self.heatmap)} candidate zones [{self.flight_source}]"
            self._update_convergence()

    def _process_negative_evidence(self, flights: List[AircraftState]) -> None:
        with self._lock:
            if not self.heatmap:
                self.status_message = f"Listening... ({len(flights)} flights monitored via {self.flight_source})"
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
            all_flights = [
                [
                    round(f.latitude, 3),
                    round(f.longitude, 3),
                    round(f.track_deg or 0.0, 1),
                    f.callsign or f.icao24,
                    round(f.altitude_m, 0),
                    round(f.velocity_mps or 0.0, 1),
                    f.origin_country or "",
                ]
                for f in self.active_flights
            ]

            return {
                "status": self.status_message,
                "paused": self._paused,
                "flight_count": len(self.active_flights),
                "active_flight_source": self.flight_source,
                "last_flight_poll": self.last_flight_poll,
                "convergence": round(self.convergence_score, 3),
                "active_source": self.active_source_id,
                "audio_level": {
                    "rms": round(self.audio.current_rms, 4),
                    "peak": round(self.audio.current_peak, 4),
                },
                "opensky_limit": {
                    "remaining": self.opensky.rate_limit_remaining,
                    "total": self.opensky.rate_limit_total,
                },
                "freq_zoom": self.freq_zoom_mode,
                "sensitivity": self.sensitivity_level,
                "min_snr_db": round(self.detector.min_snr_db, 1),
                "waterfall": {
                    "b64": self.waterfall_b64,
                    "w": 256,
                    "h": 128,
                    "f_min": round(self.waterfall_freq_range[0], 1),
                    "f_max": round(self.waterfall_freq_range[1], 1),
                },
                "doppler_active": self.current_signature is not None,
                "signature": (
                    {
                        "f0": round(self.current_signature.f0, 1),
                        "t_cpa": round(self.current_signature.t_cpa_rel, 1),
                        "v_est": round(self.current_signature.estimated_speed_mps, 1),
                        "slope": round(self.current_signature.slope_cpa, 2),
                        "confidence": round(self.current_signature.confidence, 2),
                        "slant_m": round(self.current_signature.estimated_slant_m, 0),
                        "curve": [
                            [round(t, 2), round(f, 1)]
                            for t, f in (self.current_signature.curve_points or [])
                        ],
                    }
                    if self.current_signature
                    else None
                ),
                "flights": all_flights,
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
