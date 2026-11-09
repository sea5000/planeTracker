"""Minimalist, zero-external-C-dependency audio capture pipeline.
Captures live audio from system microphones (via ALSA/PipeWire arecord or ffmpeg)
or replays audio files for simulation/testing, writing into a continuous thread-safe ring buffer.
"""

from __future__ import annotations
import logging
import os
import shutil
import subprocess
import threading
import time
from typing import Dict, List, Optional
import numpy as np

logger = logging.getLogger(__name__)


class AudioRingBuffer:
    """Thread-safe circular ring buffer for continuous 1D audio samples."""

    def __init__(self, capacity_samples: int):
        self.capacity = capacity_samples
        self.buffer = np.zeros(capacity_samples, dtype=np.float32)
        self.write_idx = 0
        self.total_written = 0
        self.lock = threading.Lock()

    def write(self, samples: np.ndarray) -> None:
        """Append new samples into circular buffer."""
        n = len(samples)
        if n == 0:
            return

        with self.lock:
            if n >= self.capacity:
                self.buffer[:] = samples[-self.capacity :]
                self.write_idx = 0
            else:
                end_idx = self.write_idx + n
                if end_idx <= self.capacity:
                    self.buffer[self.write_idx : end_idx] = samples
                else:
                    first_part = self.capacity - self.write_idx
                    self.buffer[self.write_idx :] = samples[:first_part]
                    self.buffer[: n - first_part] = samples[first_part:]
                self.write_idx = (self.write_idx + n) % self.capacity
            self.total_written += n

    def get_latest(self, num_samples: int) -> np.ndarray:
        """Retrieve the most recent num_samples."""
        with self.lock:
            count = min(num_samples, self.capacity, self.total_written)
            if count == 0:
                return np.zeros(0, dtype=np.float32)

            start_idx = (self.write_idx - count) % self.capacity
            if start_idx + count <= self.capacity:
                return self.buffer[start_idx : start_idx + count].copy()
            else:
                first_part = self.capacity - start_idx
                return np.concatenate((self.buffer[start_idx:], self.buffer[: count - first_part]))


class AudioCaptureStream:
    """Captures audio from microphone or file in a background worker."""

    def __init__(
        self,
        sample_rate: int = 16000,
        buffer_seconds: float = 60.0,
        source: str = "default",
        file_path: Optional[str] = None,
    ):
        self.sample_rate = sample_rate
        self.buffer_seconds = buffer_seconds
        self.source = source
        self.file_path = file_path
        self.buffer = AudioRingBuffer(int(sample_rate * buffer_seconds))
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()

    @staticmethod
    def list_devices() -> List[Dict[str, str]]:
        """List available audio capture sources and replay options."""
        devices: List[Dict[str, str]] = [
            {"id": "default", "name": "Default Microphone / System Audio", "type": "hardware"}
        ]

        # Enumerate PulseAudio / PipeWire sources
        try:
            p = subprocess.run(["pactl", "list", "sources"], capture_output=True, text=True, timeout=2)
            current_name = None
            for line in p.stdout.splitlines():
                line = line.strip()
                if line.startswith("Name:"):
                    current_name = line.split(":", 1)[1].strip()
                elif line.startswith("Description:") and current_name:
                    desc = line.split(":", 1)[1].strip()
                    if current_name != "default":
                        devices.append({"id": current_name, "name": desc, "type": "hardware"})
                    current_name = None
        except Exception:
            pass

        # Add pre-recorded test clips if present
        if os.path.exists("TestAudioClip.m4a"):
            devices.append({"id": "file:TestAudioClip.m4a", "name": "📁 TestAudioClip.m4a (Recorded Flyover)", "type": "file"})
        if os.path.exists("cache/simulated_flyover.wav"):
            devices.append({"id": "file:cache/simulated_flyover.wav", "name": "⚡ Synthetic Simulation Flyover", "type": "file"})

        return devices

    def switch_source(self, source_id: str) -> None:
        """Dynamically switch audio source at runtime."""
        with self._lock:
            was_running = self._running
            if was_running:
                self.stop()

            if source_id.startswith("file:"):
                self.file_path = source_id.split("file:", 1)[1]
                self.source = "default"
            else:
                self.file_path = None
                self.source = source_id

            if was_running:
                self.start()
            logger.info("Audio source switched to: %s", source_id)

    def start(self) -> None:
        """Start capturing in background thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True, name="AudioCapture")
        self._thread.start()
        logger.info("Audio capture started (source: %s, rate: %dHz)", self.file_path or self.source, self.sample_rate)

    def stop(self) -> None:
        """Stop audio capture."""
        self._running = False
        if self._proc:
            try:
                self._proc.terminate()
            except Exception:
                pass
        if self._thread:
            self._thread.join(timeout=2.0)
        logger.info("Audio capture stopped")

    def _capture_loop(self) -> None:
        chunk_samples = int(self.sample_rate * 0.1)  # 100ms chunks
        chunk_bytes = chunk_samples * 2  # 16-bit signed PCM = 2 bytes/sample

        cmd = []
        if self.file_path and os.path.exists(self.file_path):
            ffmpeg_bin = shutil.which("ffmpeg") or "/home/linuxbrew/.linuxbrew/bin/ffmpeg"
            cmd = [
                ffmpeg_bin,
                "-re",  # Read input at native frame rate (realtime simulation)
                "-i", self.file_path,
                "-f", "s16le",
                "-ac", "1",
                "-ar", str(self.sample_rate),
                "-",
            ]
        else:
            # Use ALSA arecord
            cmd = [
                "arecord",
                "-q",
                "-D", self.source,
                "-t", "raw",
                "-f", "S16_LE",
                "-r", str(self.sample_rate),
                "-c", "1",
            ]

        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            while self._running:
                raw = self._proc.stdout.read(chunk_bytes)
                if not raw:
                    if self.file_path:
                        # Loop file in replay mode
                        logger.info("Looping replay audio file...")
                        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                        continue
                    break

                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                self.buffer.write(samples)
        except Exception as e:
            logger.error("Audio capture loop error: %s", e)
        finally:
            if self._proc:
                try:
                    self._proc.kill()
                except Exception:
                    pass

    def get_latest(self, duration_seconds: float) -> np.ndarray:
        """Return the latest N seconds of audio as float32 array."""
        num_samples = int(self.sample_rate * duration_seconds)
        return self.buffer.get_latest(num_samples)
