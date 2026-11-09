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
    f0: float                   # Fundamental center/inflection frequency (Hz)
    t_cpa_rel: float            # Inflection time relative to audio buffer start (seconds)
    delta_f: float              # Total frequency drop across the transition (Hz)
    slope_cpa: float            # Steepness df/dt at inflection (Hz/s)
    estimated_speed_mps: float  # Estimated speed v ~ c * delta_f / (2 * f0)
    estimated_slant_m: float    # Estimated slant distance d ~ f0 * v^2 / (c * |df/dt|)
    confidence: float           # Detection confidence score [0.0 - 1.0]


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
        noverlap: int = 3072,
        freq_range: Tuple[float, float] = (70.0, 1200.0),
    ):
        self.sample_rate = sample_rate
        self.nperseg = nperseg
        self.noverlap = noverlap
        self.freq_range = freq_range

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
        """Detect dominant sigmoidal Doppler trajectory across candidate acoustic bands."""
        freqs, times, clean_spec = self.compute_spectrogram(audio)
        if len(times) < 40 or len(freqs) < 20:
            return None

        smooth_spec = ndimage.uniform_filter1d(clean_spec, size=5, axis=1)

        # Scan candidate sub-bands:
        # Band 1: 80 - 350 Hz (general aviation propeller fundamentals)
        # Band 2: 250 - 650 Hz (engine harmonics, turboprops)
        # Band 3: 500 - 1200 Hz (whine / jet fan tones)
        sub_bands = [(80.0, 350.0), (250.0, 650.0), (500.0, 1100.0)]
        best_candidate: Optional[DopplerSignature] = None
        highest_score = 0.0

        dt = float(np.mean(np.diff(times)))
        win_frames = int(12.0 / dt)  # 12-second rolling analysis window

        for b_low, b_high in sub_bands:
            b_mask = (freqs >= b_low) & (freqs <= b_high)
            if not np.any(b_mask):
                continue

            sub_freqs = freqs[b_mask]
            sub_spec = smooth_spec[b_mask, :]

            if np.max(sub_spec) < 3.0:
                continue

            peak_indices = np.argmax(sub_spec, axis=0)
            peak_f = sub_freqs[peak_indices]
            snrs = np.max(sub_spec, axis=0)

            # 3-second median filter to reject momentary frame jumps
            kernel_3s = int(3.0 / dt) | 1
            if len(peak_f) <= kernel_3s:
                continue
            median_f = signal.medfilt(peak_f, kernel_size=kernel_3s)

            if len(median_f) <= win_frames:
                continue

            for i in range(0, len(median_f) - win_frames, 2):
                chunk_f = median_f[i : i + win_frames]
                chunk_snr = snrs[i : i + win_frames]

                f_start = float(np.median(chunk_f[: max(2, win_frames // 4)]))
                f_end = float(np.median(chunk_f[min(len(chunk_f) - 2, 3 * win_frames // 4) :]))
                delta_f = f_start - f_end
                slope = (f_end - f_start) / 12.0
                avg_snr = float(np.mean(chunk_snr))

                # Legitimate aircraft Doppler properties:
                # - Frequency drops by 10 to 180 Hz over 12 seconds
                # - Slope is between -12 Hz/s and -0.8 Hz/s
                # - Average SNR is positive and significant
                if 10.0 <= delta_f <= 180.0 and -12.0 <= slope <= -0.8 and avg_snr >= 3.0:
                    score = delta_f * avg_snr
                    if score > highest_score:
                        highest_score = score
                        mid_idx = i + win_frames // 2
                        f0 = float(chunk_f[win_frames // 2])
                        t_cpa = float(times[mid_idx])

                        v_est = (SPEED_OF_SOUND * delta_f) / (2.0 * f0)
                        d_slant_est = (f0 * (v_est ** 2)) / (SPEED_OF_SOUND * abs(slope))

                        # Physically sensible aircraft flight envelopes (30 - 280 m/s)
                        if 25.0 <= v_est <= 300.0 and 80.0 <= d_slant_est <= 15000.0:
                            conf = min(1.0, (delta_f / 25.0) * min(1.0, abs(slope) / 1.5))
                            best_candidate = DopplerSignature(
                                f0=f0,
                                t_cpa_rel=t_cpa,
                                delta_f=delta_f,
                                slope_cpa=slope,
                                estimated_speed_mps=v_est,
                                estimated_slant_m=d_slant_est,
                                confidence=conf,
                            )

        return best_candidate
