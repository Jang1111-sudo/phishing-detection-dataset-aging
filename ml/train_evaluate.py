r"""
train_evaluate.py - Person 2: implement + evaluate RF and XGBoost.

  E1  in-distribution test (Person 1's fixed 80/20 split), overall + per source
  E2  cross-dataset (train Mendeley -> test PhiUSIIL and reverse)
  E3  STATIC model on NEW data (PhishTank 2025-26 + fresh Tranco): overall + per quarter
Then saves the better classifier (by in-distribution F1) as models/current.
Usage:  python train_evaluate.py [--view host|full]
"""
import argparse, json, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from models import make_model, metrics, xgb_label

HERE = Path(__file__).resolve().parent
CACHE, RES, MODELS = HERE / "cache", HERE / "results", HERE / "models"
RES.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)


def fit(name, X, y):
    t = time.time()
    m = make_model(name).fit(X, y)
    print(f"   trained {name} on {len(X):,} rows in {time.time()-t:.0f}s", flush=True)
    return m


def main(view):
    Xb, mb = pd.read_pickle(CACHE / f"base_{view}.pkl")
    Xn, mn = pd.read_pickle(CACHE / f"new_{view}.pkl")
    vocab = json.load(open(CACHE / "tld_vocab.json"))
    tr, te = (mb.split == "train").values, (mb.split == "test").values
    rows, trained = [], {}

    for name in ("RF", "XGB"):
        print(f"[{view}] {name}", flush=True)
        m = fit(name, Xb[tr], mb.label[tr]); trained[name] = m
        p = m.predict_proba(Xb[te])[:, 1]
        rows.append(dict(view=view, model=name, experiment="E1 in-distribution", subset="all", **metrics(mb.label[te].values, p)))
        for s in ("mendeley", "phiusiil"):
            k = (mb.source[te] == s).values
            rows.append(dict(view=view, model=name, experiment="E1 in-distribution", subset=s, **metrics(mb.label[te].values[k], p[k])))
        pn = m.predict_proba(Xn)[:, 1]
        rows.append(dict(view=view, model=name, experiment="E3 static on new data", subset="all", **metrics(mn.label.values, pn)))
        for q in sorted(mn.period.dropna().unique()):
            k = (mn.period == q).values
            rows.append(dict(view=view, model=name, experiment="E3 static on new data", subset=q, **metrics(mn.label.values[k], pn[k])))
        # E2 cross-dataset
        for a, b in (("mendeley", "phiusiil"), ("phiusiil", "mendeley")):
            ka, kb = ((mb.source == a) & tr).values, ((mb.source == b) & te).values
            mm = make_model(name).fit(Xb[ka], mb.label[ka])
            rows.append(dict(view=view, model=name, experiment="E2 cross-dataset", subset=f"{a}->{b}", **metrics(mb.label[kb].values, mm.predict_proba(Xb[kb])[:, 1])))

    res = pd.DataFrame(rows)
    res.to_csv(RES / f"metrics_{view}.csv", index=False)

    # feature importance
    imp = pd.DataFrame({n: pd.Series(getattr(m, "feature_importances_", np.nan), index=Xb.columns) for n, m in trained.items()})
    imp.sort_values(imp.columns[0], ascending=False).to_csv(RES / f"feature_importance_{view}.csv")

    # choose + save
    e1 = res[(res.experiment == "E1 in-distribution") & (res.subset == "all")].set_index("model")
    best = e1.f1.idxmax()
    out = MODELS / f"static_{view}"; out.mkdir(exist_ok=True)
    for n, m in trained.items():
        joblib.dump(m, out / f"{n}.joblib")
    json.dump({"view": view, "features": list(Xb.columns), "tld_vocab": vocab, "best": best,
               "xgb_is_real_xgboost": xgb_label() == "XGBoost"}, open(out / "meta.json", "w"), indent=1)
    print(f"[{view}] best by in-distribution F1: {best}")
    show = res[res.subset.isin(["all"])][["model", "experiment", "accuracy", "precision", "recall", "f1", "fpr", "auc"]]
    print(show.round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--view", default="host", choices=["host", "full"])
    main(ap.parse_args().view)
