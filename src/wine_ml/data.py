"""Chargement, nettoyage, encodage et découpage des données."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_raw() -> pd.DataFrame:
    """Concatène vins rouges et blancs, avec une variable catégorielle `type`."""
    red = pd.read_csv(config.RED_FILE, sep=";").assign(type="red")
    white = pd.read_csv(config.WHITE_FILE, sep=";").assign(type="white")
    return pd.concat([red, white], ignore_index=True)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Les doublons exacts gonfleraient artificiellement le score si une copie
    tombait dans l'apprentissage et l'autre dans le test."""
    return df.drop_duplicates().reset_index(drop=True)


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """Encodage one-hot de `type` (2 modalités -> une seule colonne binaire is_red)."""
    out = df.copy()
    out["is_red"] = (out.pop("type") == "red").astype(int)
    return out


def make_target(quality) -> pd.Series:
    return (pd.Series(quality) >= config.GOOD_THRESHOLD).astype(int).rename("good")


def feature_columns() -> list[str]:
    return config.PHYSICO_CHEMICAL + ["is_red"]


def prepare(dedup: bool = True):
    """Retourne X (12 variables) et y (1 = bon vin) après nettoyage et encodage."""
    df = load_raw()
    if dedup:
        df = remove_duplicates(df)
    df = encode(df)
    return df[feature_columns()], make_target(df[config.TARGET_RAW]).values


def split(X, y):
    """Découpage stratifié 80 / 20 : le test est mis de côté et utilisé une seule fois."""
    return train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y,
                            random_state=config.RANDOM_STATE)
