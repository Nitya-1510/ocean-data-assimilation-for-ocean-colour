"""
server.py -- a tiny local web server (Python standard library only, nothing extra to install).

    python demo/server.py                      then open  http://localhost:8000

  GET  /            the page (demo/index.html)
  GET  /api/info    grid size, test-day range, available methods, land mask
  GET  /api/run?start=1900&gap=0.5&seed=1   run the model, return maps and errors as JSON
"""
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from source_text import adapt  # noqa: E402
from core import Engine  # noqa: E402
from metrics_data import load_metrics  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = None


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionError, OSError):                       # the browser cancelled the request (reload etc.): harmless
            pass

    def _page(self, name):
        html = adapt(open(os.path.join(HERE, name), encoding="utf-8").read(), ENGINE.cfg.data.source)
        if name == "index.html":                                 # put the metrics straight into the page: no extra request needed
            m = json.dumps(load_metrics(ENGINE.cfg) or None)
            html = html.replace("<script>\n", "<script>window.MET_PRE=" + m + ";</script>\n<script>\n", 1)
        return html.encode()

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                self._send(200, self._page("index.html"), "text/html; charset=utf-8")
            elif u.path == "/how-it-works.html":
                self._send(200, self._page("how-it-works.html"), "text/html; charset=utf-8")
            elif u.path == "/api/metrics":
                self._send(200, json.dumps(load_metrics(ENGINE.cfg) or {}).encode(), "application/json")
            elif u.path == "/api/info":
                self._send(200, json.dumps(ENGINE.info()).encode(), "application/json")
            elif u.path == "/api/run":
                r = ENGINE.run_scenario(float(q.get("start", 1900)), float(q.get("gap", 0.5)), int(q.get("seed", 0)))
                self._send(200, json.dumps(r).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")
        except Exception as e:                                   # show the error in the page instead of dying silently
            self._send(500, json.dumps({"error": repr(e)}).encode(), "application/json")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print("loading model and data ...")
    ENGINE = Engine(os.environ.get("DEMO_CONFIG", "configs/lklg_medium.yaml"), os.environ.get("DEMO_SET", "").split())
    print(f"ready: open http://localhost:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
