r"""
Adapter around Shreya's features.py

The adapter need for testing because Shreya's features.py code and my test_extractor.py are slightly different.
"""

import json
import os
from pathlib import Path
from features import extract

EXTRACTOR_VERSION = "v1"
VIEW = os.environ.get("MLCS_VIEW", "host")

_VOCAB_FILE = Path(__file__).resolve().parent / "cache" / "tld_vocab.json"
TLD_VOCAB = json.load(open(_VOCAB_FILE)) if _VOCAB_FILE.exists() else []

def extract_features(url, view=None):
    """Same features as build matrix, for a single URL. Never raises."""
    view = view or VIEW
    try:
        return {k: float(v) for k,v in extract(url, view, TLD_VOCAB).items()}
    except Exception:
        #same keys, all zero - computed from a harmless URL so the key set never changes
        return {k: 0.0 for k in extract("http://a.com", view, TLD_VOCAB)}