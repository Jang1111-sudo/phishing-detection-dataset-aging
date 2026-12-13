r"""
app.py - tiny local web page for the detector (standard library only).

    python ml/app.py            ->  open http://localhost:8000
Type a URL -> verdict + warning + reasons.  "Report this site" writes a user flag into
Person 1's flags.db (status 'pending'); verify_flags.py / retrain.py take it from there.
"""
import html
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs
from detector import PhishingDetector
from flag_store import connect, add_flag

DET = PhishingDetector()
COLORS = {"high": "#b3261e", "medium": "#c77700", "low-medium": "#8a7b00", "low": "#1b7a3d", "n/a": "#555"}
PAGE = """<!doctype html><meta charset=utf-8><title>Phishing check</title>
<style>body{{font-family:system-ui;max-width:680px;margin:40px auto;padding:0 16px}}
input[type=text]{{width:100%;padding:10px;font-size:16px;box-sizing:border-box}}
button{{padding:9px 16px;margin-top:8px;font-size:15px}}
.box{{border-left:6px solid {c};background:#f5f5f5;padding:12px 16px;margin-top:20px}}</style>
<h2>Phishing website check</h2>
<form method=post action=/check><input type=text name=url placeholder="https://example.com/login" value="{v}" autofocus>
<button>Check</button></form>{body}"""


def result_html(r):
    prob = "" if r["probability"] is None else f"<p>Phishing probability: <b>{r['probability']:.0%}</b> (risk: {r['risk']})</p>"
    reasons = "".join(f"<li>{html.escape(x)}</li>" for x in r.get("reasons", []))
    rep = (f"<form method=post action=/report><input type=hidden name=url value=\"{html.escape(r['url'], quote=True)}\">"
           "<button>Report this site as phishing</button></form>")
    return (f"<div class=box><h3>{r['verdict'].upper()}</h3><p>{html.escape(r['warning'])}</p>{prob}"
            f"<ul>{reasons}</ul>{rep}</div>"), COLORS.get(r["risk"], "#555")


class H(BaseHTTPRequestHandler):
    def _send(self, body, color="#555", url=""):
        data = PAGE.format(body=body, c=color, v=html.escape(url, quote=True)).encode()
        self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        self._send("")

    def do_POST(self):
        form = parse_qs(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode())
        url = form.get("url", [""])[0].strip()
        if self.path == "/report":
            try:
                fid, new = add_flag(connect(), url, reporter="web-user")
                self._send(f"<div class=box><p>Thank you - reported (id {fid}). It will be verified before it is used for training.</p></div>", "#1b7a3d", url)
            except ValueError as ex:
                self._send(f"<div class=box><p>{html.escape(str(ex))}</p></div>", "#b3261e", url)
            return
        body, color = result_html(DET.check(url))
        self._send(body, color, url)


if __name__ == "__main__":
    print("Open http://localhost:8000"); HTTPServer(("127.0.0.1", 8000), H).serve_forever()
