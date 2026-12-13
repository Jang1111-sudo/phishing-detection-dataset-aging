
r"""
Preprocessing

1. Unify labels: label = 1 means PHISHING, 0 means  LEGITIMATE (both dataset)
2. Normalize URLs and remove duplicate URLs
   (if the same URL has two different labels -> drop it, because it is unreliable)
3. Add 'source' and 'era' columns (needed for the aging experiment)
4. Add a fixed, stratified train/test split column
5. Save clean files + one combined URL list for the shared feature extractor

Outputs
 phiusiil_clean.csv
 mendeley_clean.csv
 urls_combined.csv
"""

from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
OUT = HERE / "processed"

#Change these if your file paths are different
PHIUSIIL_PATH = HERE / "uci_phiusiil/phiusiil+phishing+url+dataset/PhiUSIIL_Phishing_URL_Dataset.csv"
MENDELEY_PATH = HERE / "mendeley_hannousse/Web_page_phishing_detection/Web_page_phishing_detection/dataset_B_05_2020.csv"

SEED = 42
TEST_SIZE = 0.2

#Make equivalent URLs look identical so duplicates are so found
def normalize_url(url):
  url = str(url).strip()
  try:
    parts = urlsplit(url)
    url = urlunsplit((parts.scheme.lower(), parts.netloc.lower(),
                      parts.path, parts.query, parts.fragment
                      ))
  except ValueError:
    pass
  #checks whether url ends with forward slash
  if url.endswith("/") and url.count("/") > 3:
    #return everything except "/"(last character)
    url = url[:-1]
  return url


def dedupe(df, name):
  #Removing duplicate URLs
  before = len(df)
  #Appies normalize_url function to every single rows of "url"
  df["url_norm"] = df["url"].map(normalize_url)

  labels_per_url = df.groupby("url_norm")["label"].nunique()
  conflicting = labels_per_url[labels_per_url > 1].index
  df = df[~df["url_norm"].isin(conflicting)]
  after_conflict = len(df)

  df = df.drop_duplicates(subset = "url_norm", keep = "first")
  print(f"[{name}] rows: {before:,} -> {len(df):,} |"
        f"rows dropped for conflicting labels: {before - after_conflict:,} | "
        f"duplicate rows removed: {after_conflict - len(df):,}"
  )
  return df

def add_split(df):
  #stratified 80/20 split
  train_idx, test_idx = train_test_split(
      df.index, test_size = TEST_SIZE, random_state = SEED, stratify = df["label"])
  df["split"] = "train"
  #select one with row : test_idx and col = "split"
  df.loc[test_idx, "split"] = "test"
  return df

def summary(df, name):
  print(f"[{name}] final: {len(df):,} rows | "
        f"phishing (1): {(df.label == 1).sum():,} | legitimate (0): {(df.label == 0).sum():,}")
  print(df.groupby("split")["label"].agg(["count", "mean"]).rename(columns={"mean": "phishing_ratio"}).round(3).to_string())
  print()

def load_phiusiil():
  df = pd.read_csv(PHIUSIIL_PATH, low_memory = False)
  df = df.rename(columns={"URL": "url"})
  df["label"] = 1 - df["label"] # why did flipping?
  df["source"] = "phiusiil"
  df["era"] = 2024 # is there any way to control the era?
  return df

def load_mendeley():
  df = pd.read_csv(MENDELEY_PATH, low_memory = False)
  df["label"] = (df["status"].str.strip().str.lower() == "phishing").astype(int)
  df = df.drop(columns = ["status"])
  df["source"] = "mendeley"
  df["era"] = 2020
  return df

def main():
  OUT.mkdir(exist_ok=True)
  cleaned=[]
  for name, loader in [("phiusiil", load_phiusiil), ("mendeley", load_mendeley)]:
    df = loader()
    df = df.dropna(subset=["url", "label"])
    df = dedupe(df,name)
    df = add_split(df)
    summary(df, name)
    df.drop(columns=["url_norm"]).to_csv(OUT / f"{name}_clean.csv", index=False)
    cleaned.append(df)

  combined = pd.concat([d[["url", "url_norm", "label", "source", "era", "split"]] for d in cleaned], ignore_index=True)
  overlap = combined["url_norm"].duplicated(keep=False).sum()
  print(f"URLs appearing in BOTH datasets: {overlap:,} rows "
        f"(kept in both; remember when comparing datasets)"
        )
  combined.drop(columns=["url_norm"]).to_csv(OUT / "urls_combined.csv", index=False)
  print(f"Saved to {OUT}")

if __name__ == "__main__":
  main()
