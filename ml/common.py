"""Paths + model-bundle helpers shared by detector / retrain / app."""
import json, shutil, sys, zipfile, io, csv
from pathlib import Path
import joblib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = HERE / "models"
CURRENT = MODELS / "current"
sys.path.insert(0, str(ROOT / "flagging"))          # Person 1's flag_store.py / verify_flags.py


def ensure_current():
    """First run: promote the better static model (from train_evaluate.py) to models/current."""
    if (CURRENT / "model.joblib").exists():
        return
    src = MODELS / "static_host"
    meta = json.load(open(src / "meta.json"))
    CURRENT.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / f"{meta['best']}.joblib", CURRENT / "model.joblib")
    meta.update(version=0, name=meta["best"], note="static model, never updated")
    json.dump(meta, open(CURRENT / "meta.json", "w"), indent=1)


def load_current():
    ensure_current()
    return joblib.load(CURRENT / "model.joblib"), json.load(open(CURRENT / "meta.json"))


def newest_tranco_zip():
    cands = sorted((ROOT / "Collector" / "data" / "raw" / "tranco").glob("*.csv.zip")) + \
            sorted((ROOT / "datasets" / "newdata_input").glob("*.csv.zip"))
    return cands[-1] if cands else None


def read_tranco(path, top_n=None):
    """-> list of (rank, domain) from a Tranco csv.zip."""
    out = []
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
        for row in csv.reader(io.TextIOWrapper(f, encoding="utf-8")):
            r = int(row[0])
            if top_n and r > top_n:
                break
            out.append((r, row[1].strip().lower()))
    return out
