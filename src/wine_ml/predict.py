"""Prédiction pour une observation (un vin) : utilisé par l'application web."""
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
	# Renvoie le dictionnaire écrit par train.py : modèle, liste des variables, seuil, scores.
	# joblib.load peut exécuter du code : à n'utiliser que sur un fichier de confiance.
	return joblib.load(path)


def predict_wine(features: dict) -> dict:
	"""`features` : les 11 mesures physico-chimiques + `type` ('red'/'white') ou `is_red`."""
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
