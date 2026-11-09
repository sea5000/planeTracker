"""Lightweight HTTP Server for the Acoustic Plane Locator.
Handles static Web UI assets, JSON state API, and runtime audio device selection.
"""

from __future__ import annotations
import json
import logging
import os
from http.server import HTTPServer, SimpleHTTPRequestHandler
from typing import Optional
from src.engine import TrackerEngine

logger = logging.getLogger(__name__)


class TrackerRequestHandler(SimpleHTTPRequestHandler):
    """Handles static web UI assets and JSON state API."""

    engine: Optional[TrackerEngine] = None
    web_dir: str = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=self.web_dir, **kwargs)

    def do_GET(self) -> None:
        if self.path == "/api/state":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            state = self.engine.get_state() if self.engine else {"status": "Engine offline"}
            self.wfile.write(json.dumps(state).encode("utf-8"))
        elif self.path == "/api/devices":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            devices = self.engine.get_devices() if self.engine else []
            self.wfile.write(json.dumps(devices).encode("utf-8"))
        elif self.path == "/api/flight_sources":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            sources = self.engine.get_flight_sources() if self.engine else []
            self.wfile.write(json.dumps(sources).encode("utf-8"))
        elif self.path in ("/", "/index.html"):
            self.path = "/index.html"
            super().do_GET()
        else:
            super().do_GET()

    def do_POST(self) -> None:
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length).decode("utf-8") if content_length > 0 else "{}"

        if self.path == "/api/set_device":
            try:
                data = json.loads(body)
                source_id = data.get("device")
                if source_id and self.engine:
                    self.engine.set_audio_source(source_id)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"success": True, "active": source_id}).encode("utf-8"))
                    return
            except Exception as e:
                logger.error("Failed to set audio source: %s", e)

            self.send_response(400)
            self.end_headers()

        elif self.path == "/api/set_flight_source":
            try:
                data = json.loads(body)
                source_id = data.get("source")
                if source_id and self.engine:
                    self.engine.set_flight_source(source_id)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"success": True, "flight_source": source_id}).encode("utf-8"))
                    return
            except Exception as e:
                logger.error("Failed to set flight source: %s", e)

            self.send_response(400)
            self.end_headers()

        elif self.path == "/api/set_freq_zoom":
            try:
                data = json.loads(body)
                mode = data.get("mode", "aviation").lower()
                if self.engine:
                    f_range = self.engine.set_freq_zoom(mode)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"success": True, "mode": mode, "freq_range": f_range}).encode("utf-8"))
                    return
            except Exception as e:
                logger.error("Failed to set frequency zoom: %s", e)

            self.send_response(400)
            self.end_headers()

        elif self.path == "/api/set_sensitivity":
            try:
                data = json.loads(body)
                level = data.get("level", "high").lower()
                if self.engine:
                    self.engine.set_sensitivity(level)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"success": True, "sensitivity": level, "min_snr_db": self.engine.detector.min_snr_db}).encode("utf-8"))
                    return
            except Exception as e:
                logger.error("Failed to set sensitivity: %s", e)

            self.send_response(400)
            self.end_headers()

        elif self.path == "/api/control":
            try:
                data = json.loads(body)
                action = data.get("action", "").lower()
                if self.engine:
                    if action in ("play", "scan", "resume"):
                        self.engine.resume()
                    elif action == "pause":
                        self.engine.pause()
                    elif action == "reset":
                        self.engine.reset()

                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"success": True, "action": action, "paused": self.engine._paused}).encode("utf-8"))
                    return
            except Exception as e:
                logger.error("Failed to execute control action: %s", e)

            self.send_response(400)
            self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        if "/api/state" in args[0]:
            return
        super().log_message(format, *args)


def run_server(engine: TrackerEngine, host: str = "127.0.0.1", port: int = 8080) -> None:
    """Run HTTP server bound to the TrackerEngine."""
    TrackerRequestHandler.engine = engine
    server = HTTPServer((host, port), TrackerRequestHandler)
    print(f"\n🌍 PlaneTracker Live Map Server running at: http://{host}:{port}\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
