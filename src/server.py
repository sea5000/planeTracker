"""Lightweight HTTP Server for the Acoustic Plane Locator.
Uses Python's standard library http.server (zero external web frameworks).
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
        elif self.path in ("/", "/index.html"):
            self.path = "/index.html"
            super().do_GET()
        else:
            super().do_GET()

    def log_message(self, format, *args):
        # Suppress spammy polling logs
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
