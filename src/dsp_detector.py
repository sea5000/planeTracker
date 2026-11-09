"""Acoustic Digital Signal Processing (DSP) & Doppler Ridge Extraction.
Computes high-resolution STFT spectrograms with broadband noise suppression (cars/wind),
sub-bin peak tracking, and robust rolling-window Doppler parameter estimation.
"""

from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from scipy import ndimage, signal

logger = logging.getLogger(__name__)

SPEED_OF_SOUND = 343.0  # m/s in standard air


@dataclass
class DopplerSignature:
    """Estimated parameters of a detected Doppler curve in ambient audio."""
    f0: float                                       # Fundamental center/inflection frequency (Hz)
    t_cpa_rel: float                                # Inflection time relative to audio buffer start (seconds)
    delta_f: float                                  # Total frequency drop across the transition (Hz)
    slope_cpa: float                                # Steepness df/dt at inflection (Hz/s)
    estimated_speed_mps: float                      # Estimated speed v ~ c * delta_f / (2 * f0)
    estimated_slant_m: float                        # Estimated slant distance d ~ f0 * v^2 / (c * |df/dt|)
    confidence: float                               # Detection confidence score [0.0 - 1.0]
    curve_points: Optional[List[Tuple[float, float]]] = None  # (t_rel, f_hz) points along detected Doppler curve


def generate_synthetic_doppler(
    duration_sec: float = 60.0,
    sample_rate: int = 16000,
    f0: float = 130.0,
    speed_mps: float = 95.0,
    slant_dist_cpa: float = 1500.0,
    t_cpa: float = 30.0,
    noise_snr_db: Optional[float] = 15.0,
) -> np.ndarray:
    """Generate a realistic synthetic aircraft Doppler audio signal for testing."""
    times = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    dt = times - t_cpa

    dist = np.sqrt((speed_mps * dt) ** 2 + slant_dist_cpa ** 2)
    v_r = -(speed_mps ** 2 * dt) / dist
    f_t = f0 * (SPEED_OF_SOUND / (SPEED_OF_SOUND - v_r))

    dt_sample = 1.0 / sample_rate
    phase = 2.0 * np.pi * np.cumsum(f_t) * dt_sample

    amplitude = slant_dist_cpa / dist
    signal_clean = amplitude * np.sin(phase)

    if noise_snr_db is not None:
        sig_power = np.mean(signal_clean ** 2)
        noise_power = sig_power / (10 ** (noise_snr_db / 10.0))
        noise = np.random.normal(0, np.sqrt(noise_power), len(times))
        audio = signal_clean + noise
    else:
        audio = signal_clean

    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = 0.95 * audio / peak
    return audio.astype(np.float32)


class DopplerDetector:
    """High-resolution audio spectral analysis and noise-resilient Doppler detector."""

    def __init__(
        self,
        sample_rate: int = 16000,
        nperseg: int = 4096,
        noverlap: int = 3328,           # Higher temporal sampling (48ms hop / ~21 fps)
        freq_range: Tuple[float, float] = (70.0, 500.0),
        min_snr_db: float = 1.0,        # Lowered from 3.0 to detect quiet / distant flights
        min_delta_f: float = 6.0,       # Lowered from 15.0 to track high-altitude or low-angle planes
        max_slope_cpa: float = -0.20,   # Lowered from -0.80 for shallower high-altitude transitions
        min_corr: float = -0.60,        # Relaxed from -0.75 for noise-resilient quiet tone tracking
    ):
        self.sample_rate = sample_rate
        self.nperseg = nperseg
        self.noverlap = noverlap
        self.freq_range = freq_range
        self.min_snr_db = min_snr_db
        self.min_delta_f = min_delta_f
        self.max_slope_cpa = max_slope_cpa
        self.min_corr = min_corr

    def set_sensitivity(self, preset: str = "high") -> None:
        """Configure detection threshold preset for quiet or loud environments."""
        if preset == "ultra":
            self.min_snr_db = 0.6
            self.min_delta_f = 5.0
            self.max_slope_cpa = -0.15
            self.min_corr = -0.55
        elif preset == "normal":
            self.min_snr_db = 2.2
            self.min_delta_f = 10.0
            self.max_slope_cpa = -0.50
            self.min_corr = -0.70
        else:  # "high" (default: optimized for quiet ambient flights)
            self.min_snr_db = 1.0
            self.min_delta_f = 6.0
            self.max_slope_cpa = -0.20
            self.min_corr = -0.60

    def compute_spectrogram(self, audio: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute narrow-band power spectrogram with broadband car/traffic noise suppression."""
        if len(audio) < self.nperseg:
            return np.zeros(0), np.zeros(0), np.zeros((0, 0))

        freqs, times, Sxx = signal.spectrogram(
            audio,
            fs=self.sample_rate,
            window="hann",
            nperseg=self.nperseg,
            noverlap=self.noverlap,
            scaling="density",
            mode="psd",
        )

        idx = np.where((freqs >= self.freq_range[0]) & (freqs <= self.freq_range[1]))[0]
        freqs_band = freqs[idx]
        Sxx_band = Sxx[idx, :]

        # 1. Temporal background normalization (removes stationary background hum)
        Sxx_db = 10.0 * np.log10(Sxx_band + 1e-12)
        temporal_bg = np.median(Sxx_db, axis=1, keepdims=True)
        norm_spec = np.maximum(0, Sxx_db - temporal_bg)

        # 2. Instantaneous broadband noise suppression:
        # Subtracting 35th percentile per time frame cancels out broadband car passes and wind gusts
        frame_floor = np.percentile(norm_spec, 35, axis=0, keepdims=True)
        clean_spec = np.maximum(0, norm_spec - frame_floor)

        return freqs_band, times, clean_spec

    def detect_doppler_candidate(self, audio: np.ndarray) -> Optional[DopplerSignature]:
        """Detect dominant sigmoidal Doppler trajectory with sub-bin precision and monotonicity verification."""
        freqs, times, clean_spec = self.compute_spectrogram(audio)
        if len(times) < 40 or len(freqs) < 20:
            return None

        smooth_spec = signal.medfilt2d(clean_spec, [3, 3])
        dt = float(np.mean(np.diff(times)))
        df = freqs[1] - freqs[0]

        # Scan targeted acoustic sub-bands:
        # Band 1: 75 - 220 Hz (piston & turboprop propeller fundamental blade passage rate)
        # Band 2: 180 - 360 Hz (engine harmonics / twin engine / commuter aircraft)
        # Band 3: 320 - 500 Hz (high order blade harmonics & turbine tones)
        sub_bands = [
            ("prop_fundamental", 75.0, 220.0),
            ("harmonic_mid", 180.0, 360.0),
            ("harmonic_high", 320.0, min(500.0, self.freq_range[1])),
        ]
        if self.freq_range[1] > 520.0:
            sub_bands.append(("high_band", 500.0, min(1000.0, self.freq_range[1])))

        best_candidate: Optional[DopplerSignature] = None
        highest_score = 0.0

        win_frames = int(14.0 / dt)  # 14-second analysis window

        for name, b_low, b_high in sub_bands:
            b_mask = (freqs >= b_low) & (freqs <= b_high)
            if not np.any(b_mask):
                continue

            sub_freqs = freqs[b_mask]
            sub_spec = smooth_spec[b_mask, :]

            if np.max(sub_spec) < self.min_snr_db:
                continue

            raw_peak_indices = np.argmax(sub_spec, axis=0)
            snrs = np.max(sub_spec, axis=0)

            # Sub-bin parabolic peak interpolation to eliminate discrete FFT bin quantization
            interp_f = []
            for col, p_idx in enumerate(raw_peak_indices):
                if 0 < p_idx < len(sub_freqs) - 1:
                    alpha = sub_spec[p_idx - 1, col]
                    beta = sub_spec[p_idx, col]
                    gamma = sub_spec[p_idx + 1, col]
                    denom = alpha - 2.0 * beta + gamma
                    delta = 0.5 * (alpha - gamma) / denom if denom != 0 else 0.0
                    interp_f.append(sub_freqs[p_idx] + np.clip(delta, -0.5, 0.5) * df)
                else:
                    interp_f.append(sub_freqs[p_idx])

            interp_f_arr = np.array(interp_f)

            # Temporal median filter to reject short transient pops/clicks
            kernel_med = int(2.5 / dt) | 1
            if len(interp_f_arr) <= kernel_med or len(interp_f_arr) <= win_frames:
                continue
            median_f = signal.medfilt(interp_f_arr, kernel_size=kernel_med)

            for i in range(0, len(median_f) - win_frames, 2):
                chunk_f = median_f[i : i + win_frames]
                chunk_snr = snrs[i : i + win_frames]
                avg_snr = float(np.mean(chunk_snr))
                if avg_snr < self.min_snr_db:
                    continue

                f_start = float(np.median(chunk_f[: max(2, win_frames // 4)]))
                f_end = float(np.median(chunk_f[min(len(chunk_f) - 2, 3 * win_frames // 4) :]))
                delta_f = f_start - f_end

                # Physical Doppler descent test:
                # 1. Frequency must monotonically decrease across transition (negative correlation)
                corr = np.corrcoef(np.arange(len(chunk_f)), chunk_f)[0, 1]
                if corr > self.min_corr or delta_f < self.min_delta_f:
                    continue

                # 2. Local CPA inflection slope:
                # Compute derivative at central inflection region (+/- 2 seconds around midpoint)
                mid = win_frames // 2
                half_cpa = max(2, int(2.0 / dt))
                cpa_chunk = chunk_f[max(0, mid - half_cpa) : min(len(chunk_f), mid + half_cpa)]
                slope_cpa = float(np.polyfit(np.arange(len(cpa_chunk)) * dt, cpa_chunk, 1)[0])

                if slope_cpa > self.max_slope_cpa:
                    continue

                f0 = float(chunk_f[mid])
                t_cpa = float(times[i + mid])

                # 3. Closed-form Doppler parameter estimation:
                # K = delta_f / (2 * |df/dt|_cpa) relates observed window delta_f to CPA inflection slope.
                # If window is shorter than the full asymptotic transition, analytically correct for tails.
                dt_half = 7.0
                K = delta_f / (2.0 * abs(slope_cpa))
                ratio = (dt_half / K) ** 2 - 1.0
                if ratio > 0.05:
                    tau = dt_half / np.sqrt(ratio)
                    v_est = (SPEED_OF_SOUND * abs(slope_cpa) * tau) / f0
                    d_slant_est = v_est * tau
                else:
                    v_est = (SPEED_OF_SOUND * delta_f) / (2.0 * f0)
                    d_slant_est = (f0 * (v_est ** 2)) / (SPEED_OF_SOUND * abs(slope_cpa))

                # Physically sensible aircraft flight envelopes (25 - 280 m/s, slant 50 - 15000 m)
                if 25.0 <= v_est <= 280.0 and 50.0 <= d_slant_est <= 15000.0:
                    score = delta_f * avg_snr * abs(corr)
                    if score > highest_score:
                        highest_score = score
                        conf = min(1.0, (delta_f / 30.0) * min(1.0, abs(slope_cpa) / 2.0) * abs(corr))

                        # Generate theoretical Doppler S-curve points over the flyover window
                        t_curve = np.linspace(max(0.0, t_cpa - 12.0), min(float(times[-1]), t_cpa + 12.0), 40)
                        dt_curve = t_curve - t_cpa
                        v_r = -(v_est ** 2 * dt_curve) / np.sqrt((v_est * dt_curve) ** 2 + d_slant_est ** 2)
                        f_curve = f0 * (SPEED_OF_SOUND / (SPEED_OF_SOUND - v_r))
                        curve_points = [(float(t), float(f)) for t, f in zip(t_curve, f_curve)]

                        best_candidate = DopplerSignature(
                            f0=f0,
                            t_cpa_rel=t_cpa,
                            delta_f=delta_f,
                            slope_cpa=slope_cpa,
                            estimated_speed_mps=v_est,
                            estimated_slant_m=d_slant_est,
                            confidence=conf,
                            curve_points=curve_points,
                        )

        return best_candidate
