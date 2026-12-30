"""Prédiction pour une observation (un vin) : utilisé par l'application web.

Charge le bundle joblib une seule fois (cache), encode la couleur
comme à l'entraînement, puis renvoie la probabilité et le verdict
au seuil enregistré.
"""
from __future__ import annotations

# lru_cache garde en mémoire le résultat d'une fonction déjà appelée.
from functools import lru_cache

import joblib
import pandas as pd

from . import config


# Le fichier du modèle est lu une seule fois, puis gardé en mémoire.
# Sans ce cache, l'application relirait environ 16 Mo à chaque champ modifié.
@lru_cache(maxsize=1)
def load_bundle(path=config.MODEL_FILE) -> dict:
	"""Charge le bundle du modèle entraîné, une seule fois grâce au cache.

	Sans ce cache, l'application relirait environ 16 Mo à chaque champ
	modifié. ``joblib.load`` peut exécuter du code : n'utiliser que
	sur un fichier de confiance.

	Args:
	    path: Chemin du fichier joblib écrit par ``train.py``.
	        Défaut : ``config.MODEL_FILE``.

	Returns:
	    Dictionnaire contenant au minimum ``model``, ``features``,
	    ``threshold`` et ``feature_ranges``.
	"""
	# Renvoie le dictionnaire écrit par train.py : modèle, liste des variables, seuil, scores.
	# joblib.load peut exécuter du code : à n'utiliser que sur un fichier de confiance.
	return joblib.load(path)


def predict_wine(features: dict) -> dict:
	"""Prédit si un vin est bon (qualité ≥ 7).

	Args:
	    features: Mesures du vin. Doit contenir les 11 variables
	        physico-chimiques et soit ``type`` (``'red'`` ou ``'white'``),
	        soit ``is_red`` (0 ou 1).

	Returns:
	    Dictionnaire avec ``proba_good`` (probabilité d'être bon),
	    ``threshold`` (seuil enregistré), ``prediction`` (libellé)
	    et ``is_good`` (``True`` si ``proba_good >= threshold``).

	Raises:
	    ValueError: Si ``type`` n'est ni ``red`` ni ``white``, ou si
	        une variable attendue par le modèle manque.
	"""
	bundle = load_bundle()
	# Copie du dictionnaire : le pop ci-dessous ne modifie pas celui de l'appelant.
	row = dict(features)
	# La couleur arrive en texte, le modèle attend is_red. Même encodage que data.encode().
	if "type" in row:
		t = row.pop("type")
		# Toute autre valeur ("rosé", "Red") est refusée. Sinon elle serait comptée comme du blanc sans prévenir.
		if t not in ("red", "white"):
			raise ValueError("type doit valoir 'red' ou 'white'")
		row["is_red"] = int(t == "red")
	# On vérifie qu'aucune des 12 variables ne manque, pour donner une erreur claire avant d'appeler le modèle.
	missing = [c for c in bundle["features"] if c not in row]
	if missing:
		raise ValueError(f"Variables manquantes : {missing}")
	# Tableau d'une seule ligne, avec les colonnes dans l'ordre vu à l'entraînement.
	X = pd.DataFrame([row])[bundle["features"]].astype(float)
	# Le pipeline applique lui-même écrêtage et standardisation. [0, 1] : première ligne, colonne "bon vin".
	proba = float(bundle["model"].predict_proba(X)[0, 1])
	# Le verdict compare la probabilité au seuil enregistré (0.30), pas à 0.5.
	return {
		"proba_good": proba, "threshold": bundle["threshold"],
		"prediction": "bon vin (qualité ≥ 7)" if proba >= bundle["threshold"] else "pas bon (qualité < 7)",
		"is_good": proba >= bundle["threshold"]}
