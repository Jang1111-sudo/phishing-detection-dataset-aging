r"""
collect.py - collects recent phishing URLs day by day from PhishTank 
and keeps an up-to-date list of legitimate domains from Tranco
"""

import csv
import datetime as dt
import gzip
import json
import logging
import os
import sys
from pathlib import Path
import requests

BASE = Path(__file__).resolve().parent / "data"
RAW_PT = BASE / "raw" / "phishtank"
RAW_TR = BASE / "raw" / "tranco"
PROC = BASE / "processed"
MASTER = PROC / "phishtank_master.csv"
LOG = BASE / "collect.log"

#PhishTank has only phishing URLs
#Tranco has only legitimate domains
#=> Neither can train or test a model.
TRANCO_URL = "https://tranco-list.eu/top-1m.csv.zip"
MASTER_FIELDS = ["phish_id", "url", "submission_time", "verification_time",
                 "target", "first_seen", "last_seen"
                 ]

#gets things ready before any downloading starts.
#It does two jobs
#(1) It creates the folders the script saves into
#(2) It sets up logging, which records what happened on each run
def setup():
    for d in (RAW_PT, RAW_TR, PROC):
        d.mkdir(parents = True, exist_ok=True)
        logging.basicConfig(
            level = logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
            handlers=[logging.FileHandler(LOG, encoding="utf-8"),
                        logging.StreamHandler(sys.stdout),  
                      ]
        )

# session() creates one download connection, 
# labelled with your PhishTank username, that every download in the script reuses
def session():
    user = os.environ.get("PHISHTANK_USER", "mlcs-student")
    #it reuses network connection because a Session() keeps same settings for every request made with it
    s = requests.Session()
    s.headers["User-Agent"] = f"phishtank/{user}"
    return s

def download(s, url, dest):
    #making temporary file name
    tmp = dest.with_suffix(dest.suffix + ".part")
    #sending the request using the session
    with s.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        #automatically closed using with and open()
        with open(tmp, "wb") as f:
            #yields the download in chunks of 2^(16)B
            for chunk in r.iter_content(1<<16):
                f.write(chunk)
    tmp.replace(dest)
    logging.info("saved %s (%.1f MB)", dest, dest.stat().st_size/ 1e6)

def fetch_phishtank(s, today):
    dest = RAW_PT / f"{today}.json.gz"
    if dest.exists():
        logging.info("PhishTank snapshot for %s already exists, skipping download", today)
        return dest
    key = os.environ.get("PHISHTANK_KEY","").strip()
    url = (f"https://data.phishtank.com/data/{key}/online-valid.json.gz" if key else "http://data.phishtank.com/data/online-valid.json.gz")
    download(s,url,dest)
    return dest

#Downloads the Tranco list of legitimate sites, but only once per week not everyday
def fetch_tranco(s, today):
    year, week, _ = dt.date.fromisoformat(today).isocalendar()
    if(any(RAW_TR.glob(f"{year}-W{week:02d}_*.csv.zip"))):
        logging.info("Tranco list for week %s-W%02d already exists, skipping", year, week)
        return 
    download(s, TRANCO_URL, RAW_TR / f"{year}-W{week:02d}_{today}.csv.zip")

def update_master(snapshot, today):
    #reading today's snapshot
    with gzip.open(snapshot, "rt", encoding="utf-8") as f:
        entries = json.load(f)

    master={}
    if MASTER.exists():
        with open(MASTER, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                master[row["phish_id"]] = row
    #"new" stands for how many URLs are newtoday
    new=0
    for e in entries:
        pid = str(e.get("phish_id"))
        if pid in master:
            master[pid]["last_seen"] = today
        else:
            master[pid] = {
                "phish_id": pid,
                "url": e.get("url",""),
                "submission_time": e.get("submission_time",""),
                "verification_time": e.get("verification_time",""),
                "target": e.get("target",""),
                "first_seen": today,
                "last_seen": today
            }
            new += 1
    #saving
    tmp = MASTER.with_suffix(".csv.part")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        #writing columns in a fixed order
        w = csv.DictWriter(f, fieldnames=MASTER_FIELDS)
        w.writeheader()
        w.writerows(master.values())
    tmp.replace(MASTER)
    logging.info("snapshot: %d entries | new today: %d | master total: %d", len(entries), new, len(master))

def main():
    setup()
    today = dt.date.today().isoformat()
    s = session()
    ok = True
    try:
        snapshot = fetch_phishtank(s, today)
        update_master(snapshot, today)
    except Exception as ex:
        ok = False
        logging.error("PhishTank step failed: %s", ex)
    try:
        fetch_tranco(s, today)
    except Exception as ex:
        ok = False
        logging.error("Tranco step failed: %s", ex)
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()


