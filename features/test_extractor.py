r"""
Extractor checker

- runs ANY extractor module, before freezing it as v1:
"""

import argparse
import importlib
import math
import numbers
import time
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent

PROCESSED = HERE.parent / "datasets" / "processed"
#"urlsimilarityindex", "tldlegitimateprob", "urlcharprob" are PhiURIIL's shortcut features
#These values were computed by PhiUSIIL's authors in their own way, so they can't be computed the same way for new URLs.
#So, performace would collapse, and we couldn't tell whether that was because the data aged or because the shortcut disappeared
FORBIDDEN = ("urlsimilarityindex", "tldlegitimateprob", "urlcharprob", "label", "status", "result", "filename", "title")
#Torture test : intentional inputs designed to break code
TRICKY_INPUTS = [
    None, float("nan"), "", "  ", "not a url", "http://", "://broken", "ftp://files.example.com/x",
    "example.com/login", "http://192.168.0.1:8080/admin", "http://[::1]/x",
    "http://paypal.com@evil.com/login", "http://xn--pple-43d.com/", "https://ünïcödé.com/päth",
    "http://a.b.c.d.e.f.example.co.uk/very/deep/path?x=1&y=2#frag",
    "http://" + "a" * 5000 + ".com/" + "b" * 5000, 12345, b"http://bytes.com",
]
#WWW_PAIRS = used to test www rule
WWW_PAIRS = [("https://www.google.com", "https://google.com"),
             ("http://www.example.org/login?x=1", "http://example.org/login?x=1")]

#print one result
def check(name, ok, detail=""):
  print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -{detail}" if detail else ""))
  return ok

#load the extractor to test
def main():
  p = argparse.ArgumentParser()
  #when we type extractor name, we have to enter file name withouy '.py'
  p.add_argument("module", nargs="?", default="extract_features",
                 help = "python file name (without .py) that defines extract_features(url)"
                 )
  p.add_argument("--data", action="store_true", help="also run on the real processed CSVs")
  args = p.parse_args()

  mod = importlib.import_module(args.module)
  #fx is the function itself. Calling fx(url) == Calling extractor.extract_features(url)
  fx = mod.extract_features
  print(f"Testing {args.module}.extract_features (version: {getattr(mod, 'EXTRACTOR_VERSION', 'not set')})\n")
  #results collects every True/False for the final count
  results = []

  # dict + fixed keys
  #ref becomes the standard every other output is compared to
  ref = fx("https://www.google.com")
  #type(ref).__name__:when we get fails, we need to know the data actual type
  results.append(check("returns a dict", isinstance(ref, dict), f"{type(ref).__name__}"))
  keys = list(ref) if isinstance(ref, dict) else []
  print(f"    {len(keys)} features: {', '.join(keys[:8])}{' ...' if len(keys) > 8 else ''}")

  #never crash + same keys on tricky inputs
  crashes, key_mismatch = [], []
  for u in TRICKY_INPUTS:
    #If the extractor crashes, catches it and records it instead of stopping.
    try:
      f = fx(u)
      if list(f) != keys:
        key_mismatch.append(repr(u)[:40])
    except Exception as ex:
      crashes.append(f"{repr(u)[:40]} -> {type(ex).__name__}")
  #crashes : an empty list counts as False -> not crashes is True
  results.append(check("never crashes on tricky inputs", not crashes, "; ".join(crashes[:3])))
  results.append(check("same feature names + order for every input", not key_mismatch, ", ".join(key_mismatch[:3])))

  #numeric only(XGBoost only accept numbers)
  non_num = [k for k, v in ref.items() if not isinstance(v, numbers.Number) or (isinstance(v, float) and math.isnan(v))]
  results.append(check("all values numeric (no text / NaN)", not non_num, ", ".join(non_num)))

  #www invariance
  diffs = []
  #www.google.com and google.com look identical
  #Because PhiUSIIL's legitimate URLs mostly have 'www.' while Tranco legitimate URLs don't
  for a, b in WWW_PAIRS:
    fa, fb = fx(a), fx(b)
    diffs += [k for k in fa if fa.get(k) != fb.get(k)]
  results.append(check("WWW.site.com == site.com (no www artifact)", not diffs,
                       "differs in: " + ", ".join(sorted(set(diffs))) if diffs else ""
                       ))

  #forbidden names
  bad = [k for k in keys if k.lower().replace("_", "") in FORBIDDEN]
  results.append(check("no dataset-derived / label features", not bad, ", ".join(bad)))

  #speed
  #an extractor that downloaded web pages would take hours to days for 300k URLs, which a slow result would reveal right away
  sample = ["http://allegrolokalnie.idealdash231.cfd/yooitl", "https://www.google.com/search?q=x",
              "http://192.168.10.5:8080/paypal/login.php"] * 3000
  t = time.time()
  for u in sample:
    fx(u)
  rate = len(sample) / max(time.time() - t, 1e-9)
  results.append(check("speed", rate > 1000, f"{rate:,.0f} URLs/s "
                        f"(~{300_000 / rate / 60:.1f} min for 300k URLs)"))

  # real data
  if args.data:
    print("\nRunning on real data:")
    for name in ("phiusiil_clean.csv", "mendeley_clean.csv", "newdata_test.csv"):
      path = PROCESSED / name
      if not path.exists():
        print(f"  (skip) {name} not found")
        continue
      #Run extractor on every real URL
      urls = pd.read_csv(path, usecols=["url"])["url"]
      t = time.time()
      feats = pd.DataFrame([fx(u) for u in urls])
      const = [c for c in feats.columns if feats[c].nunique() <= 1]
      #It passes when the columns are exactly standard names in order, and no cell is NaN
      ok = list(feats.columns) == keys and not feats.isna().any().any()
      results.append(check(f"{name}: {len(urls):,} URLs", ok,
                          f"{time.time() - t : .0f}s, constant columns: {const or 'none'}"))
  print(f"\n{sum(results)} / {len(results)} checks passed -> "
        + ("READY to freeze as v1" if all(results) else "fix the FAIL items before freezing"))

if __name__ == "__main__":
  main()

