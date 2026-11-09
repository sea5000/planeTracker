"""Main entrypoint for the Acoustic Plane Locator.
Initializes TrackerEngine and runs the local Web UI server.
"""

from __future__ import annotations
import argparse
import logging
import os
import sys
import time

from src.audio_capture import AudioCaptureStream
from src.dsp_detector import generate_synthetic_doppler
from src.engine import TrackerEngine
from src.server import run_server


def setup_simulation_audio() -> str:
    """Generate a temporary synthetic Doppler audio WAV for simulation testing."""
    import wave
    sim_path = "cache/simulated_flyover.wav"
    os.makedirs("cache", exist_ok=True)
    if not os.path.exists(sim_path):
        print("Generating synthetic test flyover audio (f0=130Hz, v=95m/s)...", flush=True)
        audio = generate_synthetic_doppler(duration_sec=60.0, f0=130.0, speed_mps=95.0, slant_dist_cpa=1500.0)
        audio_int16 = (audio * 32767).astype("<i2")
        with wave.open(sim_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(audio_int16.tobytes())
    return sim_path


def main():
    parser = argparse.ArgumentParser(description="Live Acoustic Doppler Global Plane Locator")
    parser.add_argument("--device", type=str, default="default", help="Audio input device (default: 'default')")
    parser.add_argument("--file", type=str, default=None, help="Replay audio from WAV/MP3/M4A file")
    parser.add_argument("--simulate", action="store_true", help="Run with simulated Doppler flyover audio")
    parser.add_argument("--port", type=int, default=8080, help="Web server port (default: 8080)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Web server host (default: 127.0.0.1)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    audio_file = args.file
    if args.simulate:
        audio_file = setup_simulation_audio()
        print(f"Simulation mode active: streaming test audio from {audio_file}", flush=True)

    print("=" * 60, flush=True)
    print("🛰️  Acoustic Doppler Plane Locator", flush=True)
    print("=" * 60, flush=True)

    engine = TrackerEngine(
        credentials_path="credentials.json",
        audio_source=args.device,
        audio_file=audio_file,
    )

    engine.start()

    try:
        run_server(engine, host=args.host, port=args.port)
    except KeyboardInterrupt:
        print("\nShutting down engine...", flush=True)
    finally:
        engine.stop()
        print("Shutdown complete.", flush=True)


if __name__ == "__main__":
    main()
