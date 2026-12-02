"""Tiny stdlib static server for the dashboard (web/)."""
from __future__ import annotations

import functools
import http.server
import socketserver
import webbrowser
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class _Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):  # quieter logs
        pass


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    handler = functools.partial(_Handler)
    with socketserver.TCPServer((host, port), handler) as httpd:
        url = f"http://{host}:{port}/index.html"
        print(f"BN-Lab dashboard serving {WEB_DIR} at {url}")
        print("Press Ctrl+C to stop.")
        if open_browser:
            try:
                webbrowser.open(url)
            except Exception:
                pass
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped.")
