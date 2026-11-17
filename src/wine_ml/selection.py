"""Sélection de variables : filtres, wrapper et méthodes embarquées (cf. cours, chap. I)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, chi2, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from . import config


def filter_scores(X: pd.DataFrame, y) -> pd.DataFrame:
    pearson = X.apply(lambda c: np.corrcoef(c, y)[0, 1])
    f_stat, _ = f_classif(X, y)
    chi, _ = chi2(MinMaxScaler().fit_transform(X), y)   # chi² : valeurs >= 0
    mi = mutual_info_classif(X, y, random_state=config.RANDOM_STATE)
    return pd.DataFrame({"pearson": pearson, "pearson_abs": pearson.abs(), "anova_f": f_stat,
                         "chi2": chi, "mutual_info": mi}, index=X.columns)


def rfe_ranking(X: pd.DataFrame, y, n_features: int) -> pd.Series:
    rfe = RFE(LogisticRegression(max_iter=5000, class_weight="balanced"),
              n_features_to_select=n_features).fit(StandardScaler().fit_transform(X), y)
    return pd.Series(rfe.ranking_, index=X.columns, name="rfe_rank")


def l1_coefficients(X: pd.DataFrame, y, C: float = 0.01) -> pd.Series:
    lr = LogisticRegression(penalty="l1", solver="liblinear", C=C, class_weight="balanced")
    lr.fit(StandardScaler().fit_transform(X), y)
    return pd.Series(np.abs(lr.coef_[0]), index=X.columns, name="l1_abs_coef")


def rf_importance(X: pd.DataFrame, y) -> pd.Series:
    rf = RandomForestClassifier(n_estimators=300, random_state=config.RANDOM_STATE, n_jobs=-1)
    rf.fit(X, y)
    return pd.Series(rf.feature_importances_, index=X.columns, name="rf_importance")


def consensus_selection(X: pd.DataFrame, y, k: int) -> tuple[list[str], pd.DataFrame]:
    """Une variable gagne un point par méthode qui la classe dans son top-k."""
    s = filter_scores(X, y)
    s["rfe_rank"] = rfe_ranking(X, y, k)
    s["l1_abs_coef"] = l1_coefficients(X, y)
    s["rf_importance"] = rf_importance(X, y)
    methods = ["pearson_abs", "anova_f", "chi2", "mutual_info", "l1_abs_coef", "rf_importance"]
    votes = pd.DataFrame({m: s[m].rank(ascending=False) <= k for m in methods})
    votes["rfe"] = s["rfe_rank"] == 1
    s["votes"] = votes.sum(axis=1)
    s = s.sort_values(["votes", "mutual_info"], ascending=False)
    return list(s.index[:k]), s
