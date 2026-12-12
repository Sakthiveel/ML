"""Serve the simulator locally; each browser keeps its own training history."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from model import TRIPS, reference_fit, simulate

ROOT = Path(__file__).resolve().parent
FILES = {
    "/": (ROOT / "web/index.html", "text/html"),
    "/app.js": (ROOT / "web/app.js", "text/javascript"),
    "/style.css": (ROOT / "web/style.css", "text/css"),
    "/vendor/plotly.min.js": (ROOT / "web/vendor/plotly.min.js", "text/javascript"),
    "/model.py": (ROOT / "model.py", "text/plain"),
    "/README.md": (ROOT / "README.md", "text/plain"),
}


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, body, kind="application/json"):
        if isinstance(body, bytes):
            data = body
        else:
            data = json.dumps(body, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/config":
            self.respond(
                200,
                {
                    "trips": TRIPS,
                    "reference": {
                        "one": reference_fit("one"),
                        "two": reference_fit("two"),
                    },
                },
            )
        elif path in FILES:
            file, kind = FILES[path]
            self.respond(200, file.read_bytes(), kind)
        else:
            self.respond(404, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/api/simulate":
            self.respond(404, {"error": "Not found"})
            return
        origin = self.headers.get("Origin")
        if origin and origin != "http://" + self.headers.get("Host", ""):
            self.respond(403, {"error": "Use the local simulator page."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError("Invalid request size.")
            request = json.loads(self.rfile.read(length))
            self.respond(200, simulate(request))
        except (ValueError, TypeError) as exc:
            self.respond(400, {"error": str(exc)})

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    print(f"Fare training simulator: http://localhost:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
