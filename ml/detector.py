r"""
detector.py - the phishing detection component (Person 2, task 4).

    python detector.py "http://paypa1-login.com/verify"
    python detector.py "http://paypa1-login.com/verify" --report      # also file a user flag

Python use:
    from detector import PhishingDetector
    d = PhishingDetector();  d.check("http://example.com/login")

Returns verdict, phishing probability, risk level, a user-facing warning and plain-language
reasons.  The model is always models/current (the latest promoted model), so retraining
(retrain.py) is picked up automatically.
"""
import argparse
import numpy as np
import pandas as pd
from common import load_current, newest_tranco_zip, read_tranco, ROOT
from features import build_matrix, explain, split_url

ALLOWLIST_TOP_N = 10_000     # same cut-off Person 1 uses in verify_flags.py


class PhishingDetector:
    def __init__(self, threshold=0.5, use_allowlist=True):
        self.model, self.meta = load_current()
        self.threshold = threshold
        self.allow = set()
        if use_allowlist and (z := newest_tranco_zip()):
            self.allow = {d for _, d in read_tranco(z, ALLOWLIST_TOP_N)}

    def check(self, url):
        host = split_url(url)[0]
        if not host or "." not in host:
            return {"url": url, "verdict": "invalid", "probability": None, "risk": "n/a",
                    "warning": "This does not look like a valid web address.", "reasons": []}
        X = build_matrix([url], self.meta["view"], self.meta["tld_vocab"])[self.meta["features"]]
        p = float(self.model.predict_proba(X)[0, 1])
        reasons = explain(url, self.meta["tld_vocab"])
        if host in self.allow:                                   # very popular site
            return {"url": url, "verdict": "legitimate", "probability": p, "risk": "low",
                    "warning": "Well-known popular website.", "reasons": [],
                    "note": f"model score {p:.2f} overridden: '{host}' is in the Tranco top {ALLOWLIST_TOP_N:,}"}
        if p >= 0.8:
            risk, verdict = "high", "phishing"
            warn = "WARNING: this website is very likely a phishing site. Do not enter any passwords or personal details."
        elif p >= self.threshold:
            risk, verdict = "medium", "phishing"
            warn = "CAUTION: this website looks suspicious. Avoid entering personal information."
        elif p >= 0.3:
            risk, verdict = "low-medium", "legitimate"
            warn = "No strong phishing signs, but treat it carefully."
        else:
            risk, verdict = "low", "legitimate"
            warn = "No phishing signs detected."
        return {"url": url, "verdict": verdict, "probability": p, "risk": risk,
                "warning": warn, "reasons": reasons, "model": f"{self.meta['name']} v{self.meta.get('version', 0)}"}


def format_result(r):
    lines = [f"URL      : {r['url']}", f"Verdict  : {r['verdict'].upper()}"]
    if r["probability"] is not None:
        lines.append(f"Phishing probability: {r['probability']:.1%}   (risk: {r['risk']})")
    lines.append(r["warning"])
    for x in r.get("reasons", []):
        lines.append(f"  - {x}")
    if r.get("note"):
        lines.append(f"  ({r['note']})")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--report", action="store_true", help="also save this URL as a user flag (Person 1's flag store)")
    ap.add_argument("--no-allowlist", action="store_true")
    a = ap.parse_args()
    d = PhishingDetector(use_allowlist=not a.no_allowlist)
    r = d.check(a.url)
    print(format_result(r))
    if a.report:
        from flag_store import connect, add_flag
        fid, new = add_flag(connect(), a.url, reporter="detector", note=f"model p={r['probability']}")
        print(f"\nReported ({'new flag' if new else 'already reported'}), id={fid}. It will be verified before any retraining.")
