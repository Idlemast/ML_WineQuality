"""Prédiction pour une observation (un vin) : utilisé par l'application web."""
from __future__ import annotations

from functools import lru_cache

import joblib
import pandas as pd

from . import config


@lru_cache(maxsize=1)
def load_bundle(path=config.MODEL_FILE) -> dict:
    return joblib.load(path)


def predict_wine(features: dict) -> dict:
    """`features` : les 11 mesures physico-chimiques + `type` ('red'/'white') ou `is_red`."""
    bundle = load_bundle()
    row = dict(features)
    if "type" in row:
        t = row.pop("type")
        if t not in ("red", "white"):
            raise ValueError("type doit valoir 'red' ou 'white'")
        row["is_red"] = int(t == "red")
    missing = [c for c in bundle["features"] if c not in row]
    if missing:
        raise ValueError(f"Variables manquantes : {missing}")
    X = pd.DataFrame([row])[bundle["features"]].astype(float)
    proba = float(bundle["model"].predict_proba(X)[0, 1])
    return {"proba_good": proba, "threshold": bundle["threshold"],
            "prediction": "bon vin (qualité ≥ 7)" if proba >= bundle["threshold"] else "pas bon (qualité < 7)",
            "is_good": proba >= bundle["threshold"]}
