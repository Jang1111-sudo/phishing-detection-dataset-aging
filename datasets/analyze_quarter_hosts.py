"""
analyze_quarter_hosts.py - Which hosts dominate the 2025-26 phishing, quarter by quarter?

Explains the E1 per-quarter recall (e.g. the 2026Q1 drop):
  1. Top hosts of the new phishing URLs in every submission quarter
  2. Share of the three QR-code services (qrco.de, q-r.to, ead.me) in 2026Q1
  3. How often those QR hosts already appear in the OLD training data

Input : processed/newdata_test.csv   (from build_newdata.py)
        processed/urls_combined.csv  (from preprocess.py)
Output: results/e1_top_hosts_by_quarter.csv
        results/e1_qr_hosts_in_training.csv
"""
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "processed"          # change if your CSVs are elsewhere
RESULTS = HERE / "results"
TOP_N = 5
QR_HOSTS = ["qrco.de", "q-r.to", "ead.me"]


def host_of(url):
    """Hostname without 'www.' (same rule as build_newdata.py)."""
    try:
        host = urlsplit(str(url)).netloc.lower()
    except ValueError:
        return ""
    host = host.split("@")[-1].split(":")[0]
    return host[4:] if host.startswith("www.") else host


def main():
    RESULTS.mkdir(exist_ok=True)

    # ---- 1. top hosts per quarter in the new phishing ----
    new = pd.read_csv(DATA / "newdata_test.csv")
    phish = new[new["label"] == 1].copy()
    phish["host"] = phish["url"].map(host_of)
    phish["quarter"] = pd.to_datetime(phish["submission_time"], utc=True).dt.tz_localize(None).dt.to_period("Q").astype(str)

    rows = []
    for q, g in phish.groupby("quarter"):
        counts = g["host"].value_counts()
        print(f"\n{q}: {len(g):,} phishing URLs")
        for host, n in counts.head(TOP_N).items():
            share = n / len(g)
            print(f"   {host:30s} {n:6,}  ({share:.1%})")
            rows.append({"quarter": q, "total_phish": len(g), "host": host,
                         "count": n, "share": round(share, 4)})
    pd.DataFrame(rows).to_csv(RESULTS / "e1_top_hosts_by_quarter.csv", index=False)

    # ---- 2. QR share in 2026Q1 ----
    q1 = phish[phish["quarter"] == "2026Q1"]
    qr = q1["host"].isin(QR_HOSTS).sum()
    print(f"\n2026Q1: {qr:,} of {len(q1):,} phish are on {QR_HOSTS} "
          f"= {qr / max(len(q1), 1):.1%}")

    # ---- 3. are the QR hosts already in the old training data? ----
    old = pd.read_csv(DATA / "urls_combined.csv")
    old["host"] = old["url"].map(host_of)
    hits = old[old["host"].isin(QR_HOSTS)]
    table = (hits.groupby(["source", "split", "label", "host"]).size()
                 .rename("rows").reset_index())
    print("\nQR hosts in the old datasets (label 1 = phishing):")
    print(table.to_string(index=False) if len(table) else "   none")
    table.to_csv(RESULTS / "e1_qr_hosts_in_training.csv", index=False)

    print(f"\nSaved -> {RESULTS}")


if __name__ == "__main__":
    main()
