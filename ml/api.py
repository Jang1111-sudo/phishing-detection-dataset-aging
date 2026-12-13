r"""
api.py - local JSON API used by the browser extension (standard library only).

    python api.py                 -> http://127.0.0.1:8765
    python api.py --db path/to/flags.db --port 8765

Endpoints
    GET  /health                  -> {"ok": true, "model": "RF v0", "view": "host"}
    POST /check   {"url": "..."}  -> verdict, probability, risk, warning, reasons
    POST /report  {"url": "..."}  -> saves a PENDING user flag in Person 1's flags.db

Safety / privacy
  * binds to 127.0.0.1 only - nothing leaves your computer
  * only browser extensions may call it (requests carrying any other Origin are refused),
    so an ordinary web page cannot use or spam it
  * when retrain.py promotes a new model, the API notices (models/current/meta.json
    changes) and reloads it automatically - the extension gets the improved model live
"""
import argparse, json, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from common import CURRENT, ensure_current
from detector import PhishingDetector
from flag_store import connect, add_flag

LOCK = threading.Lock()
STATE = {"det": None, "mtime": None, "cache": {}}
DB = None


def detector():
    """Current detector; reloads (and clears the result cache) if the model was replaced."""
    ensure_current()
    mt = (CURRENT / "meta.json").stat().st_mtime
    with LOCK:
        if STATE["det"] is None or STATE["mtime"] != mt:
            STATE.update(det=PhishingDetector(), mtime=mt, cache={})
            d = STATE["det"]
            print(f"[api] loaded model {d.meta['name']} v{d.meta.get('version', 0)} ({d.meta['view']} view)", flush=True)
        return STATE["det"]


def check(url):
    d = detector()
    with LOCK:
        hit = STATE["cache"].get(url)
    if hit:
        return hit
    r = d.check(url)
    with LOCK:
        if len(STATE["cache"]) > 5000:
            STATE["cache"].clear()
        STATE["cache"][url] = r
    return r


def valid_url(u):
    return isinstance(u, str) and 4 < len(u) <= 2048 and u.lower().startswith(("http://", "https://"))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):          # quiet
        pass

    def _origin_ok(self):
        o = self.headers.get("Origin")
        return o is None or o.startswith(("chrome-extension://", "moz-extension://"))

    def _send(self, code, obj=None):
        body = b"" if obj is None else json.dumps(obj).encode()
        self.send_response(code)
        o = self.headers.get("Origin")
        if o and self._origin_ok():
            self.send_header("Access-Control-Allow-Origin", o)
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self._send(204 if self._origin_ok() else 403)

    def do_GET(self):
        if not self._origin_ok():
            return self._send(403, {"error": "forbidden origin"})
        if self.path == "/health":
            d = detector()
            return self._send(200, {"ok": True, "model": f"{d.meta['name']} v{d.meta.get('version', 0)}", "view": d.meta["view"]})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._origin_ok():
            return self._send(403, {"error": "forbidden origin"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            url = json.loads(self.rfile.read(min(n, 8192)) or b"{}").get("url")
        except Exception:
            return self._send(400, {"error": "bad json"})
        if not valid_url(url):
            return self._send(400, {"error": "need an http(s) url"})
        if self.path == "/check":
            return self._send(200, check(url))
        if self.path == "/report":
            try:
                fid, new = add_flag(connect(DB) if DB else connect(), url, reporter="extension", note="reported from browser extension")
                return self._send(200, {"ok": True, "flag_id": fid, "new": bool(new)})
            except ValueError as ex:
                return self._send(400, {"error": str(ex)})
        self._send(404, {"error": "not found"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--db", default=None, help="flags.db to write reports to (default: Person 1's flagging/flags.db)")
    a = ap.parse_args(); DB = a.db
    detector()
    print(f"[api] listening on http://127.0.0.1:{a.port}  (Ctrl+C to stop)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
