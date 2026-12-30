"""Tests unitaires : lancer `pytest` à la racine du projet.

Couvre le nettoyage, l'encodage, l'écrêtage sans fuite, le choix
du seuil, la sélection de variables, l'entraînement des pipelines
et la prédiction du modèle sauvegardé.
"""
# pytest exécute toutes les fonctions dont le nom commence par test_. Un test échoue si un assert est faux.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Rend le package wine_ml importable sans l'installer, comme dans app.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wine_ml import config, data, modeling, preprocessing, selection  # noqa: E402

# Vrai si les deux CSV sont présents. Sert à sauter le test qui en a besoin.
DATA_OK = config.RED_FILE.exists() and config.WHITE_FILE.exists()


# Le seuil est inclus : 7 doit donner 1, et 6 doit donner 0.
def test_make_target_threshold():
	"""La note 7 est un bon vin ; 6 ne l'est pas."""
	assert data.make_target([3, 6, 7, 8, 9]).tolist() == [0, 0, 1, 1, 1]


# La colonne texte disparaît et is_red contient les bonnes valeurs, dans le bon ordre.
def test_encode_type():
	"""``type`` disparaît et ``is_red`` vaut 1 pour le rouge, 0 pour le blanc."""
	df = pd.DataFrame({"type": ["red", "white", "red"], "alcohol": [10, 11, 12]})
	out = data.encode(df)
	assert "type" not in out and out["is_red"].tolist() == [1, 0, 1]


# Les lignes 1 et 2 sont identiques : il doit rester 2 lignes sur 3.
def test_remove_duplicates():
	"""Deux lignes identiques n'en laissent qu'une."""
	df = pd.DataFrame({"a": [1, 1, 2], "b": [3, 3, 4]})
	assert len(data.remove_duplicates(df)) == 2


# Cinq valeurs normales et une énorme : seule la dernière doit être signalée.
def test_iqr_outliers():
	"""Une valeur très éloignée des autres est signalée comme aberrante."""
	X = pd.DataFrame({"a": [1, 2, 3, 4, 5, 100.0]})
	assert preprocessing.iqr_outliers(X)["a"].tolist() == [False] * 5 + [True]


# Le test le plus important contre la fuite d'information.
def test_winsorizer_learns_bounds_on_train_only():
	"""Les bornes viennent de l'apprentissage, pas des données transformées."""
	# Apprentissage sur les entiers 0 à 10 : les quantiles 10% et 90% valent 1 et 9.
	# reshape(-1, 1) met les valeurs en colonne, la forme attendue par scikit-learn.
	w = preprocessing.Winsorizer(0.1, 0.9).fit(np.arange(11.0).reshape(-1, 1))
	# Nouvelles données avec deux extrêmes : elles doivent être ramenées à 1 et 9, sans recalcul des bornes.
	out = w.transform(np.array([[-50.0], [5.0], [50.0]]))
	assert out.ravel().tolist() == [1.0, 5.0, 9.0]


# Un seuil entre 0.30 et 0.35 sépare parfaitement les deux classes, le F1 doit donc valoir 1.
def test_best_threshold():
	"""Un seuil qui sépare parfaitement les classes donne un F1 de 1."""
	y = np.array([0, 0, 0, 1, 1])
	p = np.array([0.1, 0.2, 0.3, 0.35, 0.9])
	t, f1 = modeling.best_threshold(y, p)
	# approx tolère les minuscules erreurs d'arrondi des nombres décimaux.
	assert 0.3 < t <= 0.35 and f1 == pytest.approx(1.0)


# Une fixture prépare des données pour les tests qui la demandent en argument.
@pytest.fixture
def toy():
	"""Jeu artificiel où seule la colonne ``signal`` prédit la classe.

	Returns:
	    Tuple ``(X, y)`` de 200 lignes et 4 colonnes.
	"""
	# Jeu artificiel de 200 lignes : la classe dépend de "signal", les trois autres colonnes sont du bruit.
	rng = np.random.default_rng(0)
	X = pd.DataFrame(rng.normal(size=(200, 4)), columns=["signal", "n1", "n2", "n3"])
	# On ajoute un peu de bruit pour que la séparation ne soit pas parfaite.
	y = (X["signal"] + 0.3 * rng.normal(size=200) > 0.8).astype(int).values
	return X, y


# La bonne réponse est connue d'avance : le vote doit placer "signal" en tête.
def test_consensus_selection_ranks_signal_first(toy):
	"""Le vote place la variable informative en tête du classement."""
	X, y = toy
	sel, scores = selection.consensus_selection(X, y, k=2)
	assert sel[0] == "signal" and "votes" in scores


# Vérifie que les 8 pipelines s'entraînent et font au moins aussi bien que le hasard.
# Le score est mesuré sur les données d'entraînement : ce test contrôle le fonctionnement, pas la qualité.
def test_models_fit_and_evaluate(toy):
	"""Chaque pipeline s'entraîne et obtient une AUC d'au moins 0,5."""
	X, y = toy
	for name, m in modeling.get_models().items():
		e = modeling.evaluate(m.fit(X, y), X, y)
		# Le nom du modèle s'affiche si l'assertion échoue.
		assert 0.5 <= e["roc_auc"] <= 1, name


# Test sur les vraies données, sauté si les CSV sont absents.
@pytest.mark.skipif(not DATA_OK, reason="données absentes")
def test_prepare_shapes_and_split():
	"""``prepare`` produit 12 colonnes et un découpage stratifié 80/20."""
	X, y = data.prepare()
	# Les 12 colonnes attendues, dans l'ordre, sans la note.
	assert list(X.columns) == config.PHYSICO_CHEMICAL + ["is_red"]
	X_tr, X_te, y_tr, y_te = data.split(X, y)
	# Le test représente 20% des vins, à une ligne près à cause de l'arrondi.
	assert len(X_te) == pytest.approx(0.2 * len(X), abs=1)
	# La part de bons vins diffère de moins d'un point entre apprentissage et test.
	assert abs(y_tr.mean() - y_te.mean()) < 0.01            # stratification


# Test du modèle sauvegardé, sauté si train.py n'a pas encore été lancé.
@pytest.mark.skipif(not config.MODEL_FILE.exists(), reason="modèle absent")
def test_predict_wine():
	"""Un vin au profil favorable a une probabilité plus haute qu'un vin dégradé."""
	from wine_ml.predict import predict_wine
	# Un blanc au profil favorable : beaucoup d'alcool, peu d'acidité volatile, peu de chlorures.
	good = {
		"fixed acidity": 6.6, "volatile acidity": 0.24, "citric acid": 0.35, "residual sugar": 2.0,
		"chlorides": 0.03, "free sulfur dioxide": 35, "total sulfur dioxide": 110, "density": 0.990,
		"pH": 3.2, "sulphates": 0.5, "alcohol": 12.8, "type": "white"}
	# Le même vin, avec quatre mesures dégradées. {**good, ...} copie good puis remplace ces valeurs.
	bad = {**good, "alcohol": 9.0, "density": 0.998, "volatile acidity": 0.7, "chlorides": 0.09}
	# On compare les deux probabilités sans fixer de valeur exacte, qui changerait à chaque réentraînement.
	assert predict_wine(good)["proba_good"] > predict_wine(bad)["proba_good"]
	# Une saisie incomplète doit lever une erreur, pas donner une prédiction fausse.
	with pytest.raises(ValueError):
		predict_wine({"alcohol": 10})
