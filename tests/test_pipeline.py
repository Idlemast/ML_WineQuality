"""Tests unitaires : lancer `pytest` à la racine du projet."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wine_ml import config, data, modeling, preprocessing, selection  # noqa: E402

DATA_OK = config.RED_FILE.exists() and config.WHITE_FILE.exists()


def test_make_target_threshold():
    assert data.make_target([3, 6, 7, 8, 9]).tolist() == [0, 0, 1, 1, 1]


def test_encode_type():
    df = pd.DataFrame({"type": ["red", "white", "red"], "alcohol": [10, 11, 12]})
    out = data.encode(df)
    assert "type" not in out and out["is_red"].tolist() == [1, 0, 1]


def test_remove_duplicates():
    df = pd.DataFrame({"a": [1, 1, 2], "b": [3, 3, 4]})
    assert len(data.remove_duplicates(df)) == 2


def test_iqr_outliers():
    X = pd.DataFrame({"a": [1, 2, 3, 4, 5, 100.0]})
    assert preprocessing.iqr_outliers(X)["a"].tolist() == [False] * 5 + [True]


def test_winsorizer_learns_bounds_on_train_only():
    w = preprocessing.Winsorizer(0.1, 0.9).fit(np.arange(11.0).reshape(-1, 1))
    out = w.transform(np.array([[-50.0], [5.0], [50.0]]))
    assert out.ravel().tolist() == [1.0, 5.0, 9.0]


def test_best_threshold():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.35, 0.9])
    t, f1 = modeling.best_threshold(y, p)
    assert 0.3 < t <= 0.35 and f1 == pytest.approx(1.0)


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 4)), columns=["signal", "n1", "n2", "n3"])
    y = (X["signal"] + 0.3 * rng.normal(size=200) > 0.8).astype(int).values
    return X, y


def test_consensus_selection_ranks_signal_first(toy):
    X, y = toy
    sel, scores = selection.consensus_selection(X, y, k=2)
    assert sel[0] == "signal" and "votes" in scores


def test_models_fit_and_evaluate(toy):
    X, y = toy
    for name, m in modeling.get_models().items():
        e = modeling.evaluate(m.fit(X, y), X, y)
        assert 0.5 <= e["roc_auc"] <= 1, name


@pytest.mark.skipif(not DATA_OK, reason="données absentes")
def test_prepare_shapes_and_split():
    X, y = data.prepare()
    assert list(X.columns) == config.PHYSICO_CHEMICAL + ["is_red"]
    X_tr, X_te, y_tr, y_te = data.split(X, y)
    assert len(X_te) == pytest.approx(0.2 * len(X), abs=1)
    assert abs(y_tr.mean() - y_te.mean()) < 0.01            # stratification


@pytest.mark.skipif(not config.MODEL_FILE.exists(), reason="modèle absent")
def test_predict_wine():
    from wine_ml.predict import predict_wine
    good = {"fixed acidity": 6.6, "volatile acidity": 0.24, "citric acid": 0.35, "residual sugar": 2.0,
            "chlorides": 0.03, "free sulfur dioxide": 35, "total sulfur dioxide": 110, "density": 0.990,
            "pH": 3.2, "sulphates": 0.5, "alcohol": 12.8, "type": "white"}
    bad = {**good, "alcohol": 9.0, "density": 0.998, "volatile acidity": 0.7, "chlorides": 0.09}
    assert predict_wine(good)["proba_good"] > predict_wine(bad)["proba_good"]
    with pytest.raises(ValueError):
        predict_wine({"alcohol": 10})
