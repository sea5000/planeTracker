"""Acoustic Digital Signal Processing (DSP) & Doppler Ridge Extraction.
Computes high-resolution STFT spectrograms with parabolic interpolation,
detects Doppler frequency transitions, and provides synthetic Doppler generation.
"""

from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from scipy import signal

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

    # Distance to aircraft: d(t) = sqrt((v * dt)^2 + d_cpa^2)
    dist = np.sqrt((speed_mps * dt) ** 2 + slant_dist_cpa ** 2)

    # Radial velocity towards observer (positive when approaching, negative receding)
    v_r = -(speed_mps ** 2 * dt) / dist

    # Doppler shifted frequency: f(t) = f0 * (c / (c - v_r))
    f_t = f0 * (SPEED_OF_SOUND / (SPEED_OF_SOUND - v_r))

    # Phase integral: phi(t) = 2 * pi * cumsum(f(t) * dt_sample)
    dt_sample = 1.0 / sample_rate
    phase = 2.0 * np.pi * np.cumsum(f_t) * dt_sample

    # Amplitude roll-off with distance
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
    """High-resolution audio spectral analysis and Doppler curve detector."""

    def __init__(
        self,
        sample_rate: int = 16000,
        nperseg: int = 4096,
        noverlap: int = 3584,
        freq_range: Tuple[float, float] = (40.0, 1500.0),
    ):
        self.sample_rate = sample_rate
        self.nperseg = nperseg
        self.noverlap = noverlap
        self.freq_range = freq_range

    def compute_spectrogram(self, audio: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute narrow-band power spectrogram focused on the aircraft frequency band."""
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
        return freqs[idx], times, Sxx[idx, :]

    def detect_doppler_candidate(self, audio: np.ndarray) -> Optional[DopplerSignature]:
        """Detect dominant sigmoidal Doppler trajectory in audio buffer using sub-bin interpolation."""
        freqs, times, Sxx = self.compute_spectrogram(audio)
        if len(times) < 50 or len(freqs) < 20:
            return None

        # Parabolic peak interpolation across bins for continuous frequency tracking
        peak_idx = np.argmax(Sxx, axis=0)
        bin_width = freqs[1] - freqs[0]
        sub_freqs = []
        for t_i, p_i in enumerate(peak_idx):
            if 0 < p_i < len(freqs) - 1:
                alpha = np.log(Sxx[p_i - 1, t_i] + 1e-12)
                beta = np.log(Sxx[p_i, t_i] + 1e-12)
                gamma = np.log(Sxx[p_i + 1, t_i] + 1e-12)
                denom = alpha - 2.0 * beta + gamma
                if abs(denom) > 1e-12:
                    delta = 0.5 * (alpha - gamma) / denom
                    sub_freqs.append(freqs[p_i] + np.clip(delta, -0.5, 0.5) * bin_width)
                else:
                    sub_freqs.append(freqs[p_i])
            else:
                sub_freqs.append(freqs[p_i])

        sub_freqs_arr = np.array(sub_freqs, dtype=np.float64)

        # Smooth and calculate derivative via Savitzky-Golay filter
        window_len = min(51, len(sub_freqs_arr) if len(sub_freqs_arr) % 2 == 1 else len(sub_freqs_arr) - 1)
        if window_len < 11:
            return None

        dt = float(np.mean(np.diff(times)))
        smooth_freqs = signal.savgol_filter(sub_freqs_arr, window_length=window_len, polyorder=3)
        deriv = signal.savgol_filter(sub_freqs_arr, window_length=window_len, polyorder=3, deriv=1, delta=dt)

        min_idx = int(np.argmin(deriv))
        min_slope = float(deriv[min_idx])
        t_cpa_rel = float(times[min_idx])
        f0 = float(smooth_freqs[min_idx])

        # Valid aircraft Doppler curves have a steep negative slope at CPA
        if not (-8.0 <= min_slope <= -0.2):
            return None

        # Total frequency drop across the recording
        n_samples = len(smooth_freqs)
        f_early = float(np.percentile(smooth_freqs[: max(10, n_samples // 4)], 90))
        f_late = float(np.percentile(smooth_freqs[min(n_samples - 10, 3 * n_samples // 4) :], 10))
        delta_f = f_early - f_late

        if delta_f < 4.0:
            return None

        # Kinematic parameter estimates:
        v_est = (SPEED_OF_SOUND * delta_f) / (2.0 * f0)
        d_slant_est = (f0 * (v_est ** 2)) / (SPEED_OF_SOUND * abs(min_slope))

        # Check physical boundaries
        if 20.0 <= v_est <= 350.0 and 100.0 <= d_slant_est <= 20000.0:
            confidence = min(1.0, (delta_f / 20.0) * min(1.0, abs(min_slope)))
            return DopplerSignature(
                f0=f0,
                t_cpa_rel=t_cpa_rel,
                delta_f=delta_f,
                slope_cpa=min_slope,
                estimated_speed_mps=v_est,
                estimated_slant_m=d_slant_est,
                confidence=confidence,
            )
        return None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Testing Doppler detector with synthetic signal...")
    audio = generate_synthetic_doppler(duration_sec=60.0, f0=130.0, speed_mps=95.0, slant_dist_cpa=1500.0, t_cpa=30.0)
    det = DopplerDetector()
    sig = det.detect_doppler_candidate(audio)
    if sig:
        print("✓ Detection SUCCESS:")
        print(f"  f0 = {sig.f0:.1f} Hz (Ground truth: 130 Hz)")
        print(f"  t_cpa = {sig.t_cpa_rel:.1f}s (Ground truth: 30.0s)")
        print(f"  delta_f = {sig.delta_f:.1f} Hz")
        print(f"  slope_cpa = {sig.slope_cpa:.2f} Hz/s")
        print(f"  estimated_speed = {sig.estimated_speed_mps:.1f} m/s (Ground truth: 95 m/s)")
        print(f"  estimated_slant = {sig.estimated_slant_m:.0f} m (Ground truth: 1500 m)")
        print(f"  confidence = {sig.confidence:.2f}")
    else:
        print("✗ No Doppler signature detected.")
