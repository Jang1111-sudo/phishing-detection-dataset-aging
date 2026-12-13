"""Classifier factory + metrics shared by all Person 2 scripts."""
import warnings
import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score)

SEED = 42
XGB_AVAILABLE = True
try:
    from xgboost import XGBClassifier
except Exception:                                   # pragma: no cover
    XGB_AVAILABLE = False


def make_model(name):
    if name == "RF":
        return RandomForestClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=-1,
                                      random_state=SEED)
    if name == "XGB":
        if XGB_AVAILABLE:
            return XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1,
                                 subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                 eval_metric="logloss", n_jobs=-1, random_state=SEED)
        warnings.warn("xgboost is NOT installed - using sklearn HistGradientBoosting as a "
                      "stand-in. Run `pip install xgboost` for the real XGBoost results.")
        return HistGradientBoostingClassifier(max_iter=300, max_depth=8, learning_rate=0.1,
                                              random_state=SEED)
    raise ValueError(name)


def xgb_label():
    return "XGBoost" if XGB_AVAILABLE else "XGBoost (stand-in: sklearn HistGradientBoosting)"


def metrics(y, prob, thr=0.5):
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": len(y), "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "fpr": fp / max(fp + tn, 1),
        "auc": roc_auc_score(y, prob) if len(set(y)) > 1 else np.nan,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }
