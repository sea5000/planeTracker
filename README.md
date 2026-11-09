# PlaneTracker: Live Acoustic Doppler Global Plane Locator

A real-time global geolocation engine that detects aircraft acoustic Doppler signatures from live ambient audio recordings and progressively isolates the listener's geographical location using live ADS-B flight feeds.

Based on acoustic Doppler localization principles (estimating fundamental tone $f_0$, Closest Point of Approach time $t_{\text{CPA}}$, velocity $v$, and slant distance $d_{\text{CPA}}$), updated continuously via Bayesian recursive heatmap filtering.

---

## Architecture Overview

```
                      ┌────────────────────────────────────────┐
                      │          Real-Time Audio Input         │
                      │     (Direct Mic / USB / Replay)        │
                      └──────────────────┬─────────────────────┘
                                         │ (16 kHz PCM)
                                         ▼
                      ┌────────────────────────────────────────┐
                      │    Doppler DSP Detector & Parabolic    │
                      │    Peak Interpolator (Savitzky-Golay)  │
                      └──────────────────┬─────────────────────┘
                                         │
                                         ▼
┌───────────────────────┐    Continuous Engine (Bayesian)   ┌───────────────────────┐
│  OpenSky Live Stream  │ ────────────────────────────────> │ Dynamic Leaflet Map   │
│ (7,000+ Global Flights│   - Forward Doppler Synthesizer   │ (Real-time Heatmap &  │
│   via OAuth2 API)     │   - Positive & Negative Evidence  │  Convergence HUD)     │
└───────────────────────┘     (Silence as a signal)         └───────────────────────┘
```

---

## Quickstart

### 1. Requirements
- Python `>= 3.12`
- Audio capture via ALSA / PipeWire / PulseAudio (or `ffmpeg`)
- `uv` package manager

### 2. Setup OpenSky Credentials
Place your OpenSky credentials in `credentials.json` (git-ignored):
```json
{
  "clientId": "your-opensky-client-id",
  "clientSecret": "your-opensky-client-secret"
}
```

### 3. Running

#### A. Live Microphone Mode
Capture live ambient audio directly from your connected microphone (USB phone mic, headset, or default interface):
```bash
uv run python3 main.py
```

#### B. Simulation Mode (Smoke Test)
Instantly stream synthetic Doppler flyover audio to verify detection and live map updates:
```bash
uv run python3 main.py --simulate
```

#### C. Custom Audio File
Replay a recorded WAV or MP3 file:
```bash
uv run python3 main.py --file path/to/recording.wav
```

Open your browser at **`http://localhost:8080`** to view the live world map, active flight counts, Doppler detection status, and candidate heatmap.
