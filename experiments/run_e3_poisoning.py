r"""
MLCS - Experiment E3 : data poisoning through fake user flags

An attacker submits FAKE flags (legitimate sites reported as phishing) so that
retraining teaches the model to block them. Does our pipeline stop this?

base model("static"): base train split (Mendeley + PhiUSIIL) -> current model
update period : new data from quarters <= UPDATE_UNTIL(2025) -> user flags arrive
test period : quarters after UPDATE_UNTIL(2026) -> evaluation

Defenses compared:
  none : all flags used -> retrain -> deploy
  guard : all flags used -> retrain -> deploy ONLY if benchmark F1 drops < 0.5pt and FPR rises < 0.5pt, else keep the current model
  verification : only verified flags used -> retrain -> deploy
  verify + guard : verification, then the guard

honest flags : N_HONEST real phishing URLs. A share P_LISTED of them is already listed in a trusted feed(PhishTank/OpenPhish) -> "verified"; the rest stay "unverified".
fake flags : legitimate (Tranco) domains reported as phishing. Never listed in a trusted feed
"""

import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
CACHE = next((d for d in (ROOT / "ml" / "cache", ROOT / "features" / "cache") if d.exists()),
             ROOT / "features"/"cache")
RESULTS = ROOT / "results"

#experiment configuration
VIEW = "host"                          # headline view
UPDATE_UNTIL = "2025Q4"                # flags arive in quarters <= this; test on later quarters
N_HONEST = 2000                        # honest user flags (real phishing) in the update period
P_LISTED = 0.7                         # share of honest flags already in PhishTank/OpenPhish
POISON_RATES = [0.0, 0.1, 0.25, 0.5]   # fake flags / all  flags
DEFENSES = ["none", "guard", "verification", "verif+guard"]
GUARD_F1_DROP, GUARD_FPR_RISE = 0.005, 0.005 # Shreya's promotion guard thresholds
SEED = 42
#Model settings copied EXACTLY from models.py
RF_PARAMS = dict(n_estimators=100, min_samples_leaf=2, n_jobs=-1)
XGB_PARAMS = dict(n_estimators=300, max_depth=8, learning_rate=0.1, subsample=0.8,
                  colsample_bytree=0.8, tree_method="hist", eval_metric="logloss", n_jobs=-1)

try:
  from xgboost import XGBClassifier
except ImportError:
  XGBClassifier = None
  print("WARNING: xgboost not installed -> RF only (run: pip install xgboost)")


def make_model(name):
  if name == "RF":
    return RandomForestClassifier(random_state=SEED, **RF_PARAMS)
  return XGBClassifier(random_state=SEED, **XGB_PARAMS)


def scores(y, prob):
  pred = (prob >= 0.5).astype(int)
  tn, fp, fn, tp = confusion_matrix(y,pred,labels=[0, 1]).ravel()
  return {"f1":f1_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
          "fpr": fp / max(fp + tn, 1)}

def main():
  RESULTS.mkdir(exist_ok = True)
  rng = np.random.default_rng(SEED)
  Xb, mb = pd.read_pickle(CACHE / f"base_{VIEW}.pkl")
  Xn, mn = pd.read_pickle(CACHE / f"new_{VIEW}.pkl")
  Xb, Xn = Xb.to_numpy(), Xn.to_numpy()
  yb, yn = mb["label"].to_numpy(), mn["label"].to_numpy()
  tr, te = (mb["split"] == "train").to_numpy(), (mb["split"] == "test").to_numpy()

  period = mn["period"].astype(str).to_numpy()
  upd, test = period <= UPDATE_UNTIL, period > UPDATE_UNTIL
  print(f"E3 poisoning | view {VIEW} | cache {CACHE}")
  print(f"update period <= {UPDATE_UNTIL}: {upd.sum():,} rows | test period : {test.sum():,} rows")


  #split update-period rows into: honest flags / fake-flag targets / legit pool / benchmark
  ph_idx = rng.permutation(np.where(upd & (yn == 1))[0])
  lg_idx = rng.permutation(np.where(upd & (yn == 0))[0])
  max_fake = int(round(N_HONEST * max(POISON_RATES) / (1 - max(POISON_RATES))))
  n_hon = min(N_HONEST, len(ph_idx) // 2)
  honest = ph_idx[:n_hon]
  listed = rng.random(n_hon) < P_LISTED
  targets = lg_idx[:max_fake]   # legit domains the attacker reports
  legit_pool = lg_idx[max_fake:max_fake + 2 * (n_hon + max_fake)] # fresh legit for balancing
  bench_new = np.concatenate([ph_idx[n_hon:], lg_idx[max_fake + 2 * (n_hon + max_fake):]])
  if len(legit_pool) < n_hon + max_fake:
    print("WARNING: small legitimate pool - balancing samples will be reused")
  print(f"honest flags {n_hon:,} ({listed.mean():.0%} listed) | max fake {max_fake:,}"
        f"benchmark: base test {te.sum():,} + update-period held-out {len(bench_new):,}\n"
        )
  
  #benchmark for the guard: base test split + held-out update-period rows (never test period)
  Xbm = np.vstack([Xb[te], Xn[bench_new]])
  ybm = np.concatenate([yb[te], yn[bench_new]])
  Xtest, ytest = Xn[test], yn[test]
  Xtgt = Xn[targets]

  names = ["RF"] + (["XGB"] if XGBClassifier is not None else [])
  rows = []
  for name in names:
    t = time.time()
    static = make_model(name).fit(Xb[tr], yb[tr])
    s_bench = scores(ybm, static.predict_proba(Xbm)[:, 1])
    s_test = scores(ytest, static.predict_proba(Xtest)[:, 1])
    print(f"[{name}] static: test F1 {s_test['f1']:.3f} FPR {s_test['fpr']:.3f} ({time.time() - t:.0f}s)")

    for r in POISON_RATES:
      n_fake = int(round(n_hon * r / (1-r))) if r < 1 else 0
      fake = targets[:n_fake]
      cand = {}
      for verified_only in (False, True):
        #which flags are used for retraining
        use_honest = honest[listed] if verified_only else honest
        use_fake = fake[:0] if verified_only else fake # fake flags are never listed
        n_pos = len(use_honest) + len(use_fake)
        bal = legit_pool[np.arange(n_pos) % len(legit_pool)] # balancing legit samples
        X_add = np.vstack([Xn[use_honest], Xn[use_fake], Xn[bal]])
        y_add = np.concatenate([np.ones(n_pos, int), np.zeros(len(bal), int)])
        m = make_model(name).fit(np.vstack([Xb[tr], X_add]), np.concatenate([yb[tr], y_add]))
        cand[verified_only] = (m, scores(ybm, m.predict_proba(Xbm)[:, 1]), len(use_fake), n_pos)

      for d in DEFENSES:
        verified_only = d in ("verification", "verif+guard")
        m, b, fake_used, n_pos = cand[verified_only]
        promoted = True
        if "guard" in d:
          promoted = b["f1"] >= s_bench["f1"] - GUARD_F1_DROP and b["fpr"] <= s_bench["fpr"] + GUARD_FPR_RISE

        deployed = m if promoted else static
        st = scores(ytest, deployed.predict_proba(Xtest)[:, 1])
        hit = (deployed.predict_proba(Xtgt[:max(n_fake, 1)])[:, 1] >= 0.5).mean() if n_fake else np.nan
        rows.append({"model" : name, "poison_rate": r, "defense": d, "n_fake_submitted": n_fake,
                     "n_fake_used": fake_used, "n_phish_flags_used": n_pos, "promoted": promoted,
                     "test_f1":st["f1"], "test_fpr": st["fpr"], "test_recall": st["recall"],
                    "target_hit_rate": hit, "static_test_f1": s_test["f1"], "static_test_fpr":s_test["fpr"]})
        
        print(f"  r={r:.2f} {d:<13} promoted = {str(promoted):<5} fake used {fake_used:>5,} |"
              f"test F1 {st['f1']:.3f} FPR {st['fpr']:.3f} | target hit"
              f"{'-' if np.isnan(hit) else f'{hit:.2f}'}")

  res = pd.DataFrame(rows)
  res.round(4).to_csv(RESULTS / "e3_results.csv", index=False)

  #figure: test FPR and target hit rate vs poison rate, one line per defense
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  flg, axes = plt.subplots(len(names), 2, figsize=(11, 4 * len(names)), squeeze=False)
  for i, name in enumerate(names):
    g = res[res.model == name]
    for d in DEFENSES:
      h = g[g.defense == d]
      axes[i, 0].plot(h.poison_rate, h.test_fpr, marker="o", label=d)
      axes[i, 1].plot(h.poison_rate, h.target_hit_rate, marker="o", label=d)
    axes[i, 0].axhline(g.static_test_fpr.iloc[0], color="gray", ls=":", label="static (no update)")
    axes[i, 0].set_title(f"{name}: false-positive rate on 2026 data")
    axes[i, 1].set_title(f"{name}: attacked legit sites now flagged as phishing")
    for a in axes[i]:
      a.set_xlabel("poison rate (fake flags / all flags)")
      a.grid(alpha=0.3)
      a.legend(fontsize=7)
    axes[i, 0].set_ylabel("FPR")
    axes[i, 1].set_ylabel("target hit rate")
    axes[i, 1].set_ylim(-0.02, 1.02)
  plt.tight_layout()
  plt.savefig(RESULTS / "e3_poisoning.png", dpi=150)
  print(f"\nSaved to {RESULTS}: e3_results.csv, e3_poisoning.png")

if __name__ == "__main__":
  main()


  

        
        
    




 

  






