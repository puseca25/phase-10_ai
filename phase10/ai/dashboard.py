"""Live training page, served from the trainer on this computer only."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).with_name("dashboard.html")
POINTS = 400


class Dashboard:
    """Holds the latest numbers. history rows: [games, seconds, win rate, standard error]."""

    def __init__(self, port, **state):
        self.state = {"stage": "Starting up", "history": [], **state}
        self.lock = threading.Lock()
        board = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/":
                    kind, body = "text/html; charset=utf-8", PAGE.read_bytes()
                elif self.path == "/data":
                    kind, body = "application/json", board.snapshot()
                else:
                    return self.send_error(404)
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.url = None
        for p in range(port, port + 10):  # another run may already use the first one
            try:
                server = ThreadingHTTPServer(("127.0.0.1", p), Handler)
            except OSError:
                continue
            server.daemon_threads = True
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.url = f"http://127.0.0.1:{p}/"
            break

    def update(self, **values):
        with self.lock:
            self.state.update(values)

    def add_point(self, *row):
        with self.lock:
            self.state["history"].append(row)

    def snapshot(self):
        with self.lock:
            state = dict(self.state)
            rows = state["history"]
            step = -(-len(rows) // POINTS) or 1
            # Thin out long runs, always keeping the newest point.
            state["history"] = rows[::-1][::step][::-1]
        return json.dumps(state).encode()
