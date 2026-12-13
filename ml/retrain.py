r"""
retrain.py - model integration with Person 1's flag pipeline (Person 2, task 5).

    python verify_flags.py        (Person 1: pending/unverified -> verified/rejected)
    python ml/retrain.py          (this script)

1. take flags with status 'verified' that were not used before (ledger = ml/models/ledger.csv)
2. extract features with the SAME extractor as the base data
3. add an equal number of fresh Tranco domains as legitimate samples (a flag only gives
   phishing examples; adding positives alone would skew the class balance)
4. retrain RF and XGBoost on base-train + all update samples so far
5. compare candidate vs. current model on a fixed benchmark; PROMOTE only if F1 does not
   drop by more than 0.5 pt AND the false-positive rate does not rise by more than 0.5 pt.
   -> a bad batch of reports cannot silently degrade the detector.
The new model lands in ml/models/v<N>/ and is copied to ml/models/current/ (used by detector.py).
Use --db to point at another flags.db, --dry-run to evaluate without promoting.
"""
import argparse, json, shutil, sqlite3, time
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
from common import HERE, ROOT, MODELS, CURRENT, ensure_current, newest_tranco_zip, read_tranco, load_current
from features import build_matrix, split_url
from models import make_model, metrics

CACHE, RES = HERE / "cache", HERE / "results"
LEDGER, UPDATE_SET = MODELS / "ledger.csv", MODELS / "update_set.pkl"
SEED = 42


def verified_flags(db):
    con = sqlite3.connect(db); con.row_factory = sqlite3.Row
    rows = con.execute("select id, url, evidence from flags where status='verified' order by id").fetchall()
    return pd.DataFrame([dict(r) for r in rows], columns=["id", "url", "evidence"])


def benchmark(view, n_new=20000):
    Xb, mb = pd.read_pickle(CACHE / f"base_{view}.pkl")
    Xn, mn = pd.read_pickle(CACHE / f"new_{view}.pkl")
    k = (mb.split == "test").values
    idx = np.random.default_rng(SEED).choice(len(Xn), size=min(n_new, len(Xn)), replace=False)
    X = pd.concat([Xb[k], Xn.iloc[idx]]); y = np.concatenate([mb.label[k].values, mn.label.iloc[idx].values])
    return X, y


def fresh_legit(n, exclude_hosts, rng):
    z = newest_tranco_zip()
    if z is None:
        print("WARNING: no Tranco zip found - cannot add legitimate samples"); return []
    doms = [d for r, d in read_tranco(z, 100_000) if d not in exclude_hosts]
    return ["https://" + d for d in rng.choice(doms, size=min(n, len(doms)), replace=False)]


def main(db, dry):
    ensure_current()
    cur_model, meta = load_current()
    view, feats, vocab = meta["view"], meta["features"], meta["tld_vocab"]
    done = set(pd.read_csv(LEDGER).flag_id) if LEDGER.exists() else set()
    vf = verified_flags(db)
    vf = vf[~vf.id.isin(done)]
    print(f"verified flags not yet used: {len(vf)}")
    if vf.empty:
        print("Nothing to learn from -> model unchanged."); return

    rng = np.random.default_rng(SEED)
    legit = fresh_legit(len(vf), {split_url(u)[0] for u in vf.url}, rng)
    add = pd.DataFrame({"url": list(vf.url) + legit, "label": [1] * len(vf) + [0] * len(legit),
                        "flag_id": list(vf.id) + [None] * len(legit)})
    add["X"] = None
    Xa = build_matrix(add.url, view, vocab)[feats]

    # accumulate update samples across runs
    prev = pd.read_pickle(UPDATE_SET) if UPDATE_SET.exists() else (pd.DataFrame(columns=feats), pd.DataFrame(columns=["url", "label", "flag_id"]))
    Xu = pd.concat([prev[0], Xa]).astype(np.float32); mu = pd.concat([prev[1], add[["url", "label", "flag_id"]]])

    Xb, mb = pd.read_pickle(CACHE / f"base_{view}.pkl"); tr = (mb.split == "train").values
    Xtr = pd.concat([Xb[tr][feats], Xu]); ytr = np.concatenate([mb.label[tr].values, mu.label.astype(int).values])
    Xbm, ybm = benchmark(view); Xbm = Xbm[feats]

    base_m = metrics(ybm, cur_model.predict_proba(Xbm)[:, 1])
    cands = {}
    for name in ("RF", "XGB"):
        t = time.time(); m = make_model(name).fit(Xtr, ytr); cands[name] = (m, metrics(ybm, m.predict_proba(Xbm)[:, 1]))
        print(f"  candidate {name}: F1 {cands[name][1]['f1']:.4f}  FPR {cands[name][1]['fpr']:.4f}  ({time.time()-t:.0f}s)")
    best = max(cands, key=lambda n: cands[n][1]["f1"]); bm, bmet = cands[best]
    ok = bmet["f1"] >= base_m["f1"] - 0.005 and bmet["fpr"] <= base_m["fpr"] + 0.005
    print(f"current ({meta['name']} v{meta.get('version', 0)}): F1 {base_m['f1']:.4f} FPR {base_m['fpr']:.4f}")
    print(f"best candidate {best}: F1 {bmet['f1']:.4f} FPR {bmet['fpr']:.4f} -> {'PROMOTE' if ok and not dry else 'KEEP CURRENT' + (' (dry run)' if dry else '')}")

    RES.mkdir(exist_ok=True)
    log = dict(time=datetime.now(timezone.utc).isoformat(timespec="seconds"), new_phish=len(vf), new_legit=len(legit),
               current_f1=base_m["f1"], current_fpr=base_m["fpr"], cand=best, cand_f1=bmet["f1"], cand_fpr=bmet["fpr"], promoted=bool(ok and not dry))
    pd.DataFrame([log]).to_csv(RES / "retrain_log.csv", mode="a", header=not (RES / "retrain_log.csv").exists(), index=False)
    if dry or not ok:
        return
    version = int(meta.get("version", 0)) + 1
    out = MODELS / f"v{version}"; out.mkdir(exist_ok=True)
    joblib.dump(bm, out / "model.joblib")
    new_meta = {**meta, "version": version, "name": best, "n_update_samples": int(len(mu)),
                "trained_at": log["time"], "benchmark_f1": bmet["f1"], "benchmark_fpr": bmet["fpr"]}
    json.dump(new_meta, open(out / "meta.json", "w"), indent=1)
    CURRENT.mkdir(exist_ok=True)
    shutil.copy(out / "model.joblib", CURRENT / "model.joblib"); shutil.copy(out / "meta.json", CURRENT / "meta.json")
    pd.to_pickle((Xu, mu), UPDATE_SET)
    pd.DataFrame({"flag_id": list(done | set(vf.id)), }).to_csv(LEDGER, index=False)
    print(f"promoted model v{version} ({best}); {len(vf)} flags added to the ledger.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "flagging" / "flags.db"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(); main(a.db, a.dry_run)
