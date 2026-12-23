"""Play in the browser: python -m phase10"""

import argparse
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .session import handle, set_bot

PAGE = Path(__file__).parent / "web" / "index.html"
LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def _reply(self, status, kind, body):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._reply(200, "text/html; charset=utf-8", PAGE.read_bytes())
        else:
            self._reply(404, "text/plain", b"not found")

    def do_POST(self):
        if self.path != "/api":
            return self._reply(404, "text/plain", b"not found")
        try:
            request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            with LOCK:
                reply = handle(request)
        except (ValueError, AttributeError):
            reply = {"error": "bad request"}
        self._reply(200, "application/json", json.dumps(reply).encode())

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(prog="phase10", description="Play Phase 10 in your browser.")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser window")
    parser.add_argument("--ai", metavar="FILE", help="play against a trained network, such as runs/king/king.npz")
    args = parser.parse_args()
    if args.ai:
        try:
            from .ai.bot import AIBot
        except ImportError:
            parser.error("--ai needs numpy: pip install -r requirements-ai.txt")
        try:
            # The same network plays every seat.
            set_bot(AIBot(args.ai), ("King", "Queen", "Jack", "Ace", "Joker"))
        except (OSError, ValueError) as e:
            parser.error(f"can't load the network: {e}")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Phase 10 is running at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
