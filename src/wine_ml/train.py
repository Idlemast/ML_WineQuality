"""Entraîne et sauvegarde le modèle final retenu dans le notebook.

Usage :  python -m wine_ml.train

Reprend les choix du notebook (Random Forest, 12 variables,
hyperparamètres) sans relancer la recherche. Le seuil de décision
est choisi en validation croisée, puis le bundle est écrit dans
``models/model.joblib``.
"""
from __future__ import annotations

import json
import warnings

# joblib enregistre un objet Python dans un fichier. Il est efficace avec les gros tableaux numpy d'une forêt.
import joblib
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

from . import config, data, modeling

# Masque les avertissements de scikit-learn pour garder une sortie lisible.
# Contrepartie : les annonces de paramètres bientôt supprimés sont cachées aussi.
warnings.filterwarnings("ignore")

# Ce script ne cherche rien : il reprend les choix faits dans le notebook, écrits en dur ci-dessous.
# Choix issus du notebook (sélection de variables + Random Search, critère AUC)
FINAL_MODEL = "Random Forest"
"""Nom du modèle final dans ``modeling.get_models()``."""
# Les 12 variables, dans l'ordre du vote de sélection (cf. notebook). L'ordre compte :
# la Random Forest tire ses variables candidates par position.
FINAL_FEATURES = [
	"alcohol", "volatile acidity", "density", "chlorides", "residual sugar", "is_red",
	"total sulfur dioxide", "sulphates", "citric acid", "pH", "fixed acidity",
	"free sulfur dioxide"]
"""Les 12 variables, dans l'ordre attendu par le modèle final."""
# 720 arbres, profondeur limitée à 24, racine carrée de 12 (soit 3) variables candidates par nœud,
# et des feuilles qui peuvent ne contenir qu'un seul vin.
FINAL_PARAMS: dict = {
	"clf__n_estimators": 720, "clf__max_depth": 24,
	"clf__max_features": "sqrt", "clf__min_samples_leaf": 1}
"""Hyperparamètres retenus par Random Search dans le notebook."""


def build_model():
	"""Construit le pipeline final, avec les hyperparamètres retenus.

	Part de la Random Forest par défaut (écrêtage, standardisation,
	forêt), puis applique ``FINAL_PARAMS`` s'ils sont définis.

	Returns:
	    Pipeline scikit-learn non entraîné.
	"""
	# On part du pipeline par défaut (écrêtage, standardisation, forêt), pas encore entraîné.
	model = modeling.get_models()[FINAL_MODEL]
	# On remplace ses réglages par les meilleurs trouvés. Le préfixe clf__ vise l'étape "clf" du pipeline.
	if FINAL_PARAMS:
		model.set_params(**FINAL_PARAMS)
	return model


def main() -> dict:
	"""Entraîne le modèle final, choisit le seuil et sauvegarde le bundle.

	Enchaîne : préparation et découpage, validation croisée (AUC et
	seuil F1 sur des probabilités hors pli), entraînement sur tout
	l'apprentissage, évaluation sur le test, puis écriture de
	``config.MODEL_FILE``.

	Returns:
	    Dictionnaire sauvegardé : modèle, variables, seuil, scores
	    et plages des variables pour l'application.
	"""
	# --- 1. Données : même nettoyage et même découpage que le notebook, grâce à la graine fixe ---
	X, y = data.prepare(dedup=True)
	X_tr, X_te, y_tr, y_te = data.split(X, y)
	# On range les colonnes dans l'ordre attendu par le modèle.
	X_tr, X_te = X_tr[FINAL_FEATURES], X_te[FINAL_FEATURES]
	# Cinq plis, chacun avec la même part de bons vins. shuffle mélange les vins avant de les répartir.
	cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)

	# --- 2. Validation croisée : estimer la qualité et choisir le seuil, sans toucher au test ---
	model = build_model()
	# Moyenne des 5 AUC, chacune mesurée sur le pli laissé de côté.
	cv_auc = cross_validate(model, X_tr, y_tr, cv=cv, scoring="roc_auc")["test_score"].mean()
	# oof ("out of fold") : pour chaque vin, la probabilité donnée par un modèle qui ne l'a pas vu à l'entraînement.
	# Avec les probabilités du modèle sur ses propres vins, presque parfaites, le seuil choisi serait mauvais.
	oof = cross_val_predict(model, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
	# Seuil qui donne le meilleur F1 sur ces probabilités : 0.30.
	threshold, cv_f1 = modeling.best_threshold(y_tr, oof)

	# --- 3. Entraînement final sur tout l'apprentissage, puis mesure sur le test ---
	# Les modèles des 5 plis étaient des copies, "model" n'est réellement entraîné qu'ici.
	model.fit(X_tr, y_tr)
	# float(v) convertit les nombres numpy en nombres Python, que JSON sait écrire.
	test = {k: float(v) for k, v in modeling.evaluate(model, X_te, y_te, threshold).items()}

	# --- 4. Sauvegarde : le modèle et tout ce qu'il faut pour s'en servir ---
	bundle = {
		# Le pipeline entier : il contient aussi les bornes d'écrêtage, les moyennes et les écarts-types appris.
		"model": model, "model_name": FINAL_MODEL, "features": FINAL_FEATURES,
		# Le seuil voyage avec le modèle, sinon l'application utiliserait 0.5 par erreur.
		"params": FINAL_PARAMS, "threshold": threshold, "cv_auc": float(cv_auc),
		"cv_f1_at_threshold": cv_f1, "test_metrics": test,
		# Minimum, médiane et maximum de chaque variable : l'application s'en sert pour remplir et borner ses champs.
		"feature_ranges": {
			c: (float(X[c].min()), float(X[c].median()), float(X[c].max()))
			for c in FINAL_FEATURES}}
	# Crée le dossier models/ s'il n'existe pas encore, sans erreur s'il existe.
	config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
	# compress=3 réduit la taille du fichier (environ 16 Mo) sans trop ralentir l'écriture.
	joblib.dump(bundle, config.MODEL_FILE, compress=3)
	# Affiche le résumé, sans le modèle ni les plages, illisibles dans un terminal.
	# ensure_ascii=False garde les accents, default=str convertit en texte ce que JSON ne connaît pas.
	print(json.dumps(
		{k: v for k, v in bundle.items() if k not in ("model", "feature_ranges")},
		indent=2, ensure_ascii=False, default=str))
	return bundle


# Vrai quand on lance "python -m wine_ml.train", faux quand un autre fichier importe ce module.
if __name__ == "__main__":
	main()
