#!/usr/bin/env python3
"""Sert la page Tarkh en local, uniquement sur la boucle locale."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    "/": (ROOT / "public" / "index.html", "text/html; charset=utf-8"),
    "/index.html": (ROOT / "public" / "index.html", "text/html; charset=utf-8"),
    "/app.js": (ROOT / "public" / "app.js", "text/javascript; charset=utf-8"),
    "/styles.css": (ROOT / "public" / "styles.css", "text/css; charset=utf-8"),
    "/lib/chat-request.js": (ROOT / "lib" / "chat-request.js", "text/javascript; charset=utf-8"),
    "/lib/benchmark.js": (ROOT / "lib" / "benchmark.js", "text/javascript; charset=utf-8"),
    "/lib/exposure.js": (ROOT / "lib" / "exposure.js", "text/javascript; charset=utf-8"),
}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        item = FILES.get(path)
        if item is None:
            self.send_error(404)
            return
        file, mime = item
        data = file.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("la page reste sur la boucle locale")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Tarkh http://{args.host}:{args.port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
