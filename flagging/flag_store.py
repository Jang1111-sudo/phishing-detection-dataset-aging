
r"""
Users can report suspicious URLs. 
Each report is saved in a small SQLite database.


status
 - pending : just reporsted, not checked yet
 - verified : confirmed phishing -> retrain
 - rejected : confirmed not phishing -> ignore
 - unverified : checked, but not source confirmed it yet -> recheck
"""

import argparse
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

DB_PATH = Path(__file__).resolve().parent / "flags.db"
STATUSES = ("pending", "verified", "rejected", "unverified")

def normalize_url(url):
  # duplicates are detected and removed
  url = str(url).strip()
  try:
    parts = urlsplit(url)
    url = urlunsplit((parts.scheme.lower(), parts.netloc.lower(),
                      parts.path, parts.query, parts.fragment
                      ))
  except ValudeError:
    pass
  if url.endswith("/") and url.count("/") > 3:
    url = url[:-1]
  return url

#Accept only http/https URLs that have a hostname
def is_valid_url(url):
  try:
    parts = urlsplit(str(url).strip())
  except ValueError:
    return False
  return parts.scheme in ("http", "https") and bool(parts.netloc)

def now():
  return datetime.now(timezone.utc).isoformat(timespec="seconds")

#when connected to sqlite, make a new table
def connect(db_path = DB_PATH):
  con = sqlite3.connect(db_path)
  con.row_factory = sqlite3.Row
  con.execute("""
      create table if not exists flags(
        id                  integer primary key autoincrement,
        url                 text not null,
        url_norm            text not null unique,
        first_flagged_at    text not null,
        last_flagged_at     text not null,
        flag_count          integer not null default 1,
        reporters           text default '',
        notes               text default '',
        status              text not null default 'pending',
        checked_at          text,
        evidence            text default ''
      )
    """)
  return con

#if the same url was already reported, increase flag_count instead of duplicating
def add_flag(con, url, reporter="", note=""):
  if not is_valid_url(url):
    raise ValueError(f"Invalid URL: {url}")
  url = url.strip()
  url_norm = normalize_url(url)
  ts = now()

  #if row is true, the flag already was reported early
  row = con.execute("select  id, reporters, notes from flags where url_norm = ?", (url_norm,)).fetchone()
  if row:
    reporters = ",".join(filter(None, [row["reporters"], reporter]))
    notes = " | ".join(filter(None, [row["notes"],note]))
    con.execute("""
        update flags set
          flag_count = flag_count + 1,
          last_flagged_at = ?,
          reporters = ?,
          notes = ?
        where id = ?
      """, (ts, reporters, notes, row["id"]))
    con.commit()
    return row["id"], False

  cur = con.execute("""insert into flags (url, url_norm, first_flagged_at, last_flagged_at, reporters, notes)
     values (?, ?, ?, ?, ?, ?)""",
                      (url, url_norm, ts, ts, reporter, note))
  con.commit()
  return cur.lastrowid, True

def list_flags(con, status=None):
  if status:
    return con.execute("select * from flags where status = ? order by id", (status,)).fetchall()
  return con.execute("select * from flags order by id").fetchall()

def set_status(con, flag_id, status, evidence=""):
  if status not in STATUSES:
    raise ValueError(f"Invalid status: {status}, status muse be one of {STATUSES}")
  con.execute("update flags set status = ?, checked_at = ?, evidence = ? where id = ?",
              (status, now(), evidence, flag_id))
  con.commit()

def stats(con):
  return {s: n for s, n in con.execute(
      "select status, count(*) from flags group by status"
  ).fetchall()}

def main():
  p = argparse.ArgumentParser(description="MLCS user flag store")
  sub = p.add_subparsers(dest="cmd", required=True)

  a = sub.add_parser("add", help="report a suspicious URL")
  a.add_argument("url")
  a.add_argument("--reporter", default="")
  a.add_argument("--note", default="")

  l = sub.add_parser("list", help="show flags")
  l.add_argument("status", nargs = "?", choices = STATUSES)

  sub.add_parser("stats", help="count flags per status")

  args = p.parse_args()
  con = connect()

  if args.cmd == "add":
    try:
      fid, is_new = add_flag(con, args.url, args.reporter, args.note)
    except ValueError as ex:
      print(f"Rejected: {ex}")
      return
    print(f"{'New Flag' if is_new else 'Already reported - count increased'}: id={fid}")
  elif args.cmd == "list":
    rows = list_flags(con, args.status)
    if not rows:
      print("(no flags)")
    for r in rows:
      print(f"[{r['id']}] {r['status']:<10} x{r['flag_count']}   {r['url']}"
            f"   (first: {r['first_flagged_at']}"
            + (f", evidence: {r['evidence']}" if r["evidence"] else "") + ")"
            )
  elif args.cmd == "stats":
    print(stats(con) or "(no flags)")

if __name__ == "__main__":
  main()

