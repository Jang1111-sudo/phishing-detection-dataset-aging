r"""
update_experiment.py - Static model vs periodically updated model (abstract's key claim).

Base training pool = Person 1's train split (Mendeley 2020 + PhiUSIIL 2024).
New data           = PhishTank (verified phish) + fresh Tranco, split into quarters.

  STATIC  : trained once on base, never updated.
  UPDATED : before testing quarter t, retrained on base + ALL new data of quarters < t
            (what the verified-sample -> retrain loop does in production).
Each quarter t >= 2nd is tested on its own, never-seen data -> clean "train on past, test on future".
Usage: python update_experiment.py [--view host|full]
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from models import make_model, metrics

HERE = Path(__file__).resolve().parent
CACHE, RES = HERE / "cache", HERE / "results"


def main(view, names=("RF", "XGB")):
    Xb, mb = pd.read_pickle(CACHE / f"base_{view}.pkl")
    Xn, mn = pd.read_pickle(CACHE / f"new_{view}.pkl")
    tr = (mb.split == "train").values
    periods = sorted(mn.period.dropna().unique())
    rows = []
    for name in names:
        static = make_model(name).fit(Xb[tr], mb.label[tr])
        for i, q in enumerate(periods):
            k = (mn.period == q).values
            ps = static.predict_proba(Xn[k])[:, 1]
            rows.append(dict(view=view, model=name, strategy="static", period=q, n_added=0, **metrics(mn.label[k].values, ps)))
            if i == 0:
                continue                                    # nothing new to learn from yet
            past = mn.period.isin(periods[:i]).values
            Xu = pd.concat([Xb[tr], Xn[past]]); yu = np.concatenate([mb.label[tr].values, mn.label[past].values])
            upd = make_model(name).fit(Xu, yu)
            pu = upd.predict_proba(Xn[k])[:, 1]
            rows.append(dict(view=view, model=name, strategy="updated", period=q, n_added=int(past.sum()), **metrics(mn.label[k].values, pu)))
            print(f"[{view}] {name} {q}: static F1={rows[-2]['f1']:.3f} FPR={rows[-2]['fpr']:.3f} | updated F1={rows[-1]['f1']:.3f} FPR={rows[-1]['fpr']:.3f}", flush=True)
    tag = "" if len(names) == 2 else "_" + names[0]
    pd.DataFrame(rows).to_csv(RES / f"update_experiment_{view}{tag}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--view", default="host", choices=["host", "full"])
    ap.add_argument("--models", default="RF,XGB")
    a = ap.parse_args()
    main(a.view, tuple(a.models.split(",")))
