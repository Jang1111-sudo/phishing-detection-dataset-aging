

r"""
Build the new data test set for the aging experiment

Phishing : from PhishTank (phishtank_master.csv)
Legitimate : from Tranco
"""

from pathlib import Path
from urllib.parse import urlsplit
import pandas as pd
from Preprocess import normalize_url

HERE = Path(__file__).resolve().parent
IN = HERE / "newdata_input"
OUT = HERE / "processed"

#only phish submitted on/after this date count as "new"
NEW_SINCE = "2025-01-01"
SEED = 42

def host_of(url):
  try:
    host = urlsplit(url).netloc.lower()
  except ValueError:
    return ""
  # drop user-info and port
  host = host.split("@")[-1].split(":")[0] 
  return host[4:] if host.startswith("www.") else host

def load_phish():
  df = pd.read_csv(IN / "Copy_of_phishtank_master.csv", low_memory=False)
  df["submission_time"] = pd.to_datetime(df["submission_time"], utc=True, errors="coerce")

  print("PhishTank phish by submission year (before filtering) : ")
  print(df["submission_time"].dt.year.value_counts().sort_index().to_string(), "\n")

  df = df[df["submission_time"] >= pd.Timestamp(NEW_SINCE, tz="UTC")]
  df = df[["url", "submission_time"]].copy()
  df["label"] = 1
  df["source"] = "phishtank"
  return df

def load_legit(n, exclude_hosts):
  zips = sorted(IN.glob("*.csv.zip"))
  if not zips:
    raise FileNotFoundError(f"No Tranco .csv.zip found in {IN}")
  tranco = pd.read_csv(zips[-1], header=None, names=["rank", "domain"])
  tranco["domain"] = tranco["domain"].str.lower().str.strip()
  #tranco["domain"].isin(exclude_hosts) checks every rows in the "domain" column and return Pandas Series(boolean)
  #Pandas uses it as a mask. It looks at every rows and keeps the rows where the value is true and drop them where the value is false
  tranco = tranco[~tranco["domain"].isin(exclude_hosts)]

  sample = tranco.sample(n=min(n, len(tranco)), random_state=SEED)
  return pd.DataFrame({
      "url": "https://" + sample["domain"],
      "submission_time" : pd.NaT, # what is this?
      "label": 0, # why is the label 0?
      "source": "tranco",
      "tranco_rank": sample["rank"].values,
  })

def main():
  old = pd.read_csv(OUT / "urls_combined.csv", usecols=["url"])
  old_urls = set(old["url"].map(normalize_url))
  old_hosts = set(old["url"].map(host_of))

  phish = load_phish()
  before = len(phish)
  #Applies normalize_url function to every rows of phish["url"]
  phish["url_norm"] = phish["url"].map(normalize_url)
  phish = phish.drop_duplicates(subset="url_norm")
  after_dedupe = len(phish)
  phish = phish[~phish["url_norm"].isin(old_urls)]
  print(f"Phish since {NEW_SINCE}: {before : } -> {len(phish)}"
        f"(duplicates: {before - after_dedupe}, already in training data: {after_dedupe - len(phish): })"
        )
  legit = load_legit(len(phish), old_hosts)
  legit["url_norm"] = legit["url"].map(normalize_url)
  print(f"Legitimate(Tranco) sampled: {len(legit):,} (domains used in training data excluded)")

  new = pd.concat([phish, legit], ignore_index=True)
  new["submission_time"] = pd.to_datetime(new["submission_time"], utc=True)
  new["month"] = new["submission_time"].dt.strftime("%Y-%m")

  print("\nPhish per submission month: ")
  print(new[new.label == 1]["month"].value_counts().sort_index().to_string())

  new.drop(columns=["url_norm"]).to_csv(OUT / "newdata_test.csv", index=False)
  print(f"\nSaved {len(new):} rows -> {OUT / 'newdata_test.csv'}"
        f"(phishing: {(new.label == 1).sum():}, legitimate: {(new.label == 0).sum():})"
  )
  

if __name__ == "__main__":
  main()


