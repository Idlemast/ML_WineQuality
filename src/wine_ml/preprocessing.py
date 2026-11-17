"""Traitement des valeurs aberrantes."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def iqr_outliers(X: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
    """Masque booléen des valeurs hors [Q1 - k.IQR, Q3 + k.IQR]."""
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    return (X < q1 - k * iqr) | (X > q3 + k * iqr)


class Winsorizer(BaseEstimator, TransformerMixin):
    """Écrête chaque variable entre ses quantiles `lower` et `upper`.

    Les bornes sont apprises sur l'apprentissage (fit) puis appliquées telles
    quelles au test : pas de fuite d'information. On garde toutes les lignes
    (pas de suppression) mais on limite l'influence des valeurs extrêmes.
    """

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.quantile(X, self.lower, axis=0)
        self.high_ = np.quantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return input_features
