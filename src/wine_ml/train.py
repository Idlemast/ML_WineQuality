"""Entraîne et sauvegarde le modèle final retenu dans le notebook.

Usage :  python -m wine_ml.train
"""
from __future__ import annotations

import json
import warnings

import joblib
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

from . import config, data, modeling

warnings.filterwarnings("ignore")

# Choix issus du notebook (sélection de variables + Random Search, critère AUC)
FINAL_MODEL = "Random Forest"
# Les 12 variables, dans l'ordre du vote de sélection (cf. notebook). L'ordre compte :
# la Random Forest tire ses variables candidates par position.
FINAL_FEATURES = ["alcohol", "volatile acidity", "density", "chlorides", "residual sugar", "is_red",
                  "total sulfur dioxide", "sulphates", "citric acid", "pH", "fixed acidity",
                  "free sulfur dioxide"]
FINAL_PARAMS: dict = {"clf__n_estimators": 720, "clf__max_depth": 24,
                       "clf__max_features": "sqrt", "clf__min_samples_leaf": 1}


def build_model():
    model = modeling.get_models()[FINAL_MODEL]
    if FINAL_PARAMS:
        model.set_params(**FINAL_PARAMS)
    return model


def main() -> dict:
    X, y = data.prepare(dedup=True)
    X_tr, X_te, y_tr, y_te = data.split(X, y)
    X_tr, X_te = X_tr[FINAL_FEATURES], X_te[FINAL_FEATURES]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)

    model = build_model()
    cv_auc = cross_validate(model, X_tr, y_tr, cv=cv, scoring="roc_auc")["test_score"].mean()
    oof = cross_val_predict(model, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    threshold, cv_f1 = modeling.best_threshold(y_tr, oof)

    model.fit(X_tr, y_tr)
    test = {k: float(v) for k, v in modeling.evaluate(model, X_te, y_te, threshold).items()}
    bundle = {"model": model, "model_name": FINAL_MODEL, "features": FINAL_FEATURES,
              "params": FINAL_PARAMS, "threshold": threshold, "cv_auc": float(cv_auc),
              "cv_f1_at_threshold": cv_f1, "test_metrics": test,
              "feature_ranges": {c: (float(X[c].min()), float(X[c].median()), float(X[c].max()))
                                 for c in FINAL_FEATURES}}
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, config.MODEL_FILE, compress=3)
    print(json.dumps({k: v for k, v in bundle.items() if k not in ("model", "feature_ranges")},
                     indent=2, ensure_ascii=False, default=str))
    return bundle


if __name__ == "__main__":
    main()
