r"""
build_features.py - turn Person 1's cleaned URL lists into feature matrices.

Inputs  (Person 1):  datasets/processed/urls_combined.csv   (training pool, has label/source/era/split)
                     datasets/processed/newdata_test.csv    (PhishTank >= 2025-01 + fresh Tranco)
Outputs:             ml/cache/base_{view}.pkl, ml/cache/new_{view}.pkl, ml/cache/tld_vocab.json
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from features import build_matrix, fit_tld_vocab

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "datasets" / "processed"
CACHE = Path(__file__).resolve().parent / "cache"
CACHE.mkdir(exist_ok=True)
SEED = 42


def assign_periods(new, freq="Q"):
    """PhishTank rows carry a real submission month. Tranco rows (legitimate) have no
    timestamp, so they are spread over the same periods in proportion to the phishing
    counts, giving every period a 50/50 class balance (documented assumption)."""
    ts = pd.to_datetime(new["submission_time"], utc=True, errors="coerce").dt.tz_localize(None)
    period = ts.dt.to_period(freq).astype(str).where(ts.notna())
    ph = new.label == 1
    counts = period[ph].value_counts()
    rng = np.random.default_rng(SEED)
    n_legit = int((~ph).sum())
    pool = rng.choice(counts.index.to_numpy(), size=n_legit, p=(counts / counts.sum()).to_numpy())
    period = period.copy()
    period[~ph] = pool
    return period


def main():
    base = pd.read_csv(PROC / "urls_combined.csv")
    new = pd.read_csv(PROC / "newdata_test.csv")
    new["period"] = assign_periods(new, "Q")

    vocab = fit_tld_vocab(base.loc[base.split == "train", "url"])
    json.dump(vocab, open(CACHE / "tld_vocab.json", "w"))
    print("TLD vocabulary (from base train URLs):", vocab)

    for view in ("host", "full"):
        Xb = build_matrix(base.url, view, vocab)
        Xn = build_matrix(new.url, view, vocab)
        pd.to_pickle((Xb, base.drop(columns=["url"]).assign(url=base.url.values)), CACHE / f"base_{view}.pkl")
        pd.to_pickle((Xn, new[["url", "label", "source", "submission_time", "month", "period"]]), CACHE / f"new_{view}.pkl")
        print(view, "base", Xb.shape, "new", Xn.shape)


if __name__ == "__main__":
    main()
