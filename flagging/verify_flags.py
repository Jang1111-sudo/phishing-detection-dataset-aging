
r"""
Checks every flag with status "pending" or "unverified" in flags.db and decides

 - verified : the URL is listed by a trusted phishing source
   (in PhishTank master list, or the OpenPhish free feed)
   -> can be added to the training data in step 6

 - rejected : the flagged hostname itself is a top legitimate site
             and no phishing source lists it -> protect from fake repot
 - unverified : no source confirms it yet -> re-checked on the next run
  (phishing feeds update daily, so it may be confimed later)
"""

import argparse
import csv
import io
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlsplit
from flag_store import connect, list_flags, normalize_url, set_status, stats

HERE = Path(__file__).resolve().parent
INPUT = HERE.parent / "datasets" / "newdata_input"
PHISHTANK_MASTER = INPUT / "Copy_of_phishtank_master.csv"
OPENPHISH_FEED = "https://openphish.com/feed.txt"
#only the most popular sites count as "surely legitimate"
TRANCO_TOP_N = 10_000

def host_of(url):
  #Hostname without 'www.', user-info or port : https://www.Site.com:8080/x -> site.com
  try:
    host = urlsplit(url).netloc.lower()
  except ValueError:
    return ""
  host = host.split("@")[-1].split(":")[0] 
  return host[4:] if host.startswith("www.") else host

#trusted sources

def load_phishtank():
  #{normalized_url: phish_id} from our own collector's master list
  if not PHISHTANK_MASTER.exists():
    print(f"WARNING: {PHISHTANK_MASTER} not found -> PhishTank check skipped")
    return {}
  with open(PHISHTANK_MASTER, newline="", encoding="utf-8") as f:
    return {normalize_url(r["url"]): r["phish_id"] for r in csv.DictReader(f)}


def load_openphish():
  #Set of normalized URLs from the OpenPhish free feed(one URL per line)
  try:
    req = urllib.request.Request(OPENPHISH_FEED, headers={"User-Agent":"mlcs-student-project"})
    with urllib.request.urlopen(req, timeout=30) as r:
      lines = r.read().decode("utf-8", errors="ignore").splitlines()
  except Exception as ex:
    print(f"WARNING: OpenPhish feed not reachable ({ex}) : OpenPhish check skipped")
    return set()
  return {normalize_url(line) for line in lines if line.strip()}

def load_tranco_top(n=TRANCO_TOP_N):
  #Set of normalized URLs of Tranco domains, from the newest Tranco zip
  zips = sorted(INPUT.glob("*.csv.zip"))
  if not zips:
    print(f"WARNINGS: no Tranco zip in {INPUT} -> Tranco check skipped")
    return set()
  top = set()
  with zipfile.ZipFile(zips[-1]) as z:
    with z.open(z.namelist()[0]) as f:
      for row in csv.reader(io.TextIOWrapper(f, encoding="utf-8")):
        if int(row[0]) > n:
          break
        top.add(row[1].strip().lower())
  return top


# decision
def decide(url_norm, phishtank, openphish, tranco_top):
  #return (status, evidence) for one flagged URL.
  if url_norm in phishtank:
    return "verified", f"PhishTank: phish_id={phishtank[url_norm]}"
  if url_norm in openphish:
    return "verified", "OpenPhish feed"
  host = host_of(url_norm)

  if host in tranco_top:
    return "rejected", f"hostname '{host}' is a Tranco top-{TRANCO_TOP_N:} site, not listed as phishing"
  return "unverified", "not listed by any source yet(re-check later)"


def main():
  p = argparse.ArgumentParser(description="Verify flagged URLs")
  p.add_argument("--no-openphish", action="store_true", help = "skip the online OpenPhish feed")
  args = p.parse_args()

  con = connect()
  to_check = list_flags(con, "pending") + list_flags(con, "unverified")
  if not to_check:
    print("Nothing to verify (no pending or unverified flags)")
    return
  
  phishtank = load_phishtank()
  openphish = set() if args.no_openphish else load_openphish()
  tranco_top = load_tranco_top()
  print(f"Sources loaded: PhishTank {len(phishtank):} URLs | OpenPhish {len(openphish):} URLs |"
  f"Tranco top {len(tranco_top): } domains\n"
  )

  for row in to_check:
    status, evidence = decide(row["url_norm"], phishtank, openphish, tranco_top)
    set_status(con,row["id"], status, evidence)
    print(f"[{row['id']}] {row['status']:>10} -> {status:<10} {row['url']}  ({evidence})")
  
  print(f"\nNow: {stats(con)}")

if __name__ == "__main__":
  main()
