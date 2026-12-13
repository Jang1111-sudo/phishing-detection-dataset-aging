r"""
Experiment E1 : dataset aging / concept drift

checking whether a model trained on old data(Mendeley(~2020), PHIUSIIL(~2024))
gets worse on NEW phishing(2025~2026).

Uses the frozen v1 features made by Shreya's build_features.py

outputs
e1_summary.csv : metrics, in-distribution vs new data (mean and std over seeds)
e1_by_quarter.csv : recall per quarter (mean and std over seeds)
e1_recall_by_quarter.png

"""

import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
CACHE = next((d for d in (ROOT / "ml" / "cache", ROOT / "features" / "cache") if d.exists()) ,ROOT / "features" / "cache")
RESULTS = ROOT / "results"

#experiment configuration
#host = headline, full = comparison
VIEWS = ["host", "full"]
TRAIN_SOURCES = ["phiusiil", "mendeley"]
SEEDS = [42, 43, 44]
#RF builds 100 trees. XGBoost builds 300
#n_jobs = -1 mean to using all CPU cores, for speed
RF_PARAMS = dict(n_estimators=100, min_samples_leaf=2,n_jobs = -1)
XGB_PARAMS = dict(n_estimators = 300, max_depth=8, learning_rate=0.1, subsample=0.8,
                  colsample_bytree=0.8, tree_method = "hist" ,eval_metric="logloss", n_jobs = -1)

#if didn't install XGBoost, display command which can install it
try:
  from xgboost import XGBClassifier
except ImportError:
  XGBClassifier = None
  print("xgboost not installed -> RF only(run: pip install xgboost)")

#each run must start from scratch
def make_models(seed):
  models = {"RF": RandomForestClassifier(random_state=seed, **RF_PARAMS)}
  if XGBClassifier:
    models["XGB"] = XGBClassifier(random_state=seed, **XGB_PARAMS)
  return models

#score the predictions
def metrics(y_true, prob, thr=0.5):
  y_pred = (prob>=thr).astype(int)
  tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
  #accuracy : share of all predictions that are correct
  #precision : of URLs flagged as phishing, how many really are
  #recall : of real phishing, how much was caught
  #F1 : one combined score
  #FPR : of legitimate sites, how many were wrongly flagged
  
  return {
    "accuracy" : accuracy_score(y_true, y_pred),
    "precision" : precision_score(y_true, y_pred, zero_division=0),
    "recall" : recall_score(y_true, y_pred, zero_division=0),
    "f1": f1_score(y_true, y_pred, zero_division=0),
    "fpr": fp/(fp + tn) if (fp+ tn) else 0.0,
    "auc": roc_auc_score(y_true, prob) if len(set(y_true)) > 1 else np.nan,
  }

def main():
  RESULTS.mkdir(exist_ok=True)
  summary, by_q=[], []

  for view in VIEWS:
    #Xb : base feature
    #mb : base meta, the infor per row
    #Xn / mn : the same for the new 2025-2026 data.
    Xb, mb = pd.read_pickle(CACHE / f"base_{view}.pkl")
    Xn, mn = pd.read_pickle(CACHE / f"new_{view}.pkl")
    Xb, Xn = Xb.to_numpy(), Xn.to_numpy()
    yn = mn["label"].to_numpy()
    phish_new = yn == 1
    print(f"\n=== view: {view} ({Xb.shape[1]} features) | base {len(Xb):,} | new {len(Xn):,} ===")

    for src in TRAIN_SOURCES:
      #in_src : True for rows from source
      #tr: True for rows from source and in the train split
      #te: True for rows from source and in the test split
      in_src = (mb["source"] == src).to_numpy()
      tr = in_src & (mb["split"] == "train").to_numpy()
      te = in_src & (mb["split"] == "test").to_numpy()
      yb = mb["label"].to_numpy()

      for seed in SEEDS:
        for name, model in make_models(seed).items():
          #starts timer to show how long each training takes
          t = time.time()
          #train
          model.fit(Xb[tr], yb[tr])
          #score : how good the model looks normally
          m_in = metrics(yb[te], model.predict(Xb[te]))
          #new 2025-26 data
          pred_new = model.predict(Xn)
          m_new = metrics(yn, pred_new)
          for test, m in (("in-distribution", m_in), ("new 2025-26", m_new)):
            summary.append({"view" : view, "train":src, "model":name, "seed":seed, "test":test, **m})


          #recall per quarter: phishing rows only
          #hit : True if the model caught it(predicted 1)
          q = pd.DataFrame({"period": mn["period"].to_numpy()[phish_new], "hit": pred_new[phish_new] == 1})
          for period, g in q.groupby("period"):
            by_q.append({"view" : view, "train":src, "model":name, "seed":seed, "period":period, "n_phish": len(g), "recall":g["hit"].mean()})

          print(f"  train={src:<8} {name:<3} seed={seed}  recall {m_in['recall']:.3f} ->"
                f"{m_new['recall']:.3f} | FPR {m_in['fpr']:.3f} -> {m_new['fpr']:.3f}"
                f"| F1 {m_in['f1']:.3f} -> {m_new['f1']:.3f} ({time.time() - t:.0f}s)"
          )

  s = pd.DataFrame(summary)
  cols = ["accuracy", "precision", "recall", "f1", "fpr"]
  s.groupby(["view", "train", "model", "test"])[cols].agg(["mean", "std"]).round(4) \
    .to_csv(RESULTS / "e1_summary.csv")
  bq = (pd.DataFrame(by_q).groupby(["view", "train", "model", "period"])
        .agg(n_phish=("n_phish", "first"), recall_mean=("recall", "mean"), recall_std = ("recall", "std")).round(4).reset_index())
  bq.to_csv(RESULTS / "e1_by_quarter.csv", index=False)

  print("\nSummary (mean over seeds):")
  print(s.groupby(["view", "train", "model", "test"])[["recall", "fpr", "f1"]].mean().round(3).to_string())


  #figure: recall per quarter(solid = host view, dashed = full view)
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  #create empty figure
  flg, ax = plt.subplots(figsize=(10, 5))
  for (view, src, name), g in bq.groupby(["view", "train", "model"]):
    ax.plot(g["period"], g["recall_mean"], marker="o",
            linestyle="-" if view == "host" else "--",
            label=f"{view} | train{src} | {name}")
  ax.set_xlabel("Phishing submission quarter (2025-26)")
  ax.set_ylabel("Recall (share of new phishing caught)")
  ax.set_title("E1: models trained on old data, tested on newer phishing")
  ax.set_ylim(0, 1.02)
  ax.grid(alpha=0.3)
  ax.legend(fontsize=7, ncol=2)
  plt.tight_layout()
  plt.savefig(RESULTS / "e1_recall_by_quarter.png", dpi=150)
  print(f"\nSaved to {RESULTS} : e1_summary.csv, e1_by_quarter.csv, e1_recall_by_quarter.png")


if __name__ == "__main__":
  main()


