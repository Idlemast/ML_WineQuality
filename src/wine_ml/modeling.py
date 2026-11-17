"""Modèles, grilles d'hyperparamètres, métriques et choix du seuil de décision."""
from __future__ import annotations

import numpy as np
from scipy.stats import loguniform, randint
from sklearn.ensemble import (AdaBoostClassifier, RandomForestClassifier,
                              StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import RANDOM_STATE
from .preprocessing import Winsorizer


def make_pipeline(clf, winsorize: bool = True) -> Pipeline:
    steps = [("winsor", Winsorizer())] if winsorize else []
    return Pipeline(steps + [("scaler", StandardScaler()), ("clf", clf)])


def get_models(winsorize: bool = True) -> dict:
    """Déséquilibre (≈ 19 % de bons vins) : class_weight='balanced' quand c'est possible."""
    rs = RANDOM_STATE
    clfs = {
        "Régression logistique": LogisticRegression(max_iter=5000, class_weight="balanced"),
        "k-NN": KNeighborsClassifier(n_neighbors=15),
        "Arbre de décision": DecisionTreeClassifier(class_weight="balanced", random_state=rs),
        "Naive Bayes": GaussianNB(),
        "SVM (RBF)": SVC(class_weight="balanced", probability=True, random_state=rs),
        "Random Forest": RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample",
                                                random_state=rs, n_jobs=-1),
        "AdaBoost": AdaBoostClassifier(n_estimators=200, random_state=rs),
        "Stacking (kNN+SVM+NB → LR)": StackingClassifier(
            estimators=[("knn", KNeighborsClassifier(n_neighbors=15)),
                        ("svm", SVC(probability=True, random_state=rs)),
                        ("nb", GaussianNB())],
            final_estimator=LogisticRegression(max_iter=5000, class_weight="balanced"), cv=5),
    }
    return {name: make_pipeline(clf, winsorize) for name, clf in clfs.items()}


REQUIRED = ["Régression logistique", "k-NN", "Arbre de décision", "Naive Bayes", "SVM (RBF)"]

PARAM_GRIDS = {   # Grid Search (exhaustif)
    "Régression logistique": {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100],
                              "clf__penalty": ["l1", "l2"], "clf__solver": ["liblinear"]},
    "k-NN": {"clf__n_neighbors": [3, 5, 9, 15, 25, 41, 61],
             "clf__weights": ["uniform", "distance"], "clf__p": [1, 2]},
    "Arbre de décision": {"clf__max_depth": [3, 4, 5, 6, 8, 10, 15, None],
                          "clf__min_samples_leaf": [1, 5, 10, 20, 40],
                          "clf__criterion": ["gini", "entropy"]},
    "Naive Bayes": {"clf__var_smoothing": np.logspace(-12, -1, 12)},
}

PARAM_DISTRIBUTIONS = {   # Random Search (aléatoire)
    "SVM (RBF)": {"clf__C": loguniform(1e-2, 1e3), "clf__gamma": loguniform(1e-3, 1e1)},
    "Random Forest": {"clf__n_estimators": randint(200, 800),
                      "clf__max_depth": [None, 8, 12, 16, 24],
                      "clf__max_features": ["sqrt", "log2", 0.5],
                      "clf__min_samples_leaf": randint(1, 8)},
    "AdaBoost": {"clf__n_estimators": randint(50, 600),
                 "clf__learning_rate": loguniform(1e-2, 2e0)},
}


def evaluate(model, X, y, threshold: float = 0.5) -> dict:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, proba),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def best_threshold(y, proba, grid=np.linspace(0.05, 0.95, 91)) -> tuple[float, float]:
    """Seuil qui maximise le F1 (à appliquer sur des probabilités hors-échantillon)."""
    f1s = [f1_score(y, proba >= t, zero_division=0) for t in grid]
    i = int(np.argmax(f1s))
    return float(grid[i]), float(f1s[i])
