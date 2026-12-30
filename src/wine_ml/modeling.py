"""Modèles, grilles d'hyperparamètres, métriques et choix du seuil de décision.

Construit les pipelines (écrêtage, standardisation, classifieur),
expose les grilles de Grid Search et Random Search, et fournit
l'évaluation ainsi que le choix du seuil qui maximise le F1.
"""
from __future__ import annotations

import numpy as np
# Lois de tirage pour le Random Search : loguniform pour des réels sur plusieurs ordres de grandeur, randint pour des entiers.
from scipy.stats import loguniform, randint
# Les trois méthodes d'ensemble, qui combinent plusieurs modèles.
from sklearn.ensemble import (
	AdaBoostClassifier, RandomForestClassifier,
	StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
	accuracy_score, confusion_matrix, f1_score,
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
	"""Emballe un classifieur dans un pipeline de prétraitement.

	En validation croisée, bornes, moyennes et écarts-types sont
	réappris sur chaque pli d'apprentissage : le pli de validation
	n'influence jamais la préparation des données. L'écrêtage passe
	avant la standardisation, sinon les extrêmes fausseraient
	moyenne et écart-type.

	Args:
	    clf: Estimateur scikit-learn (étape nommée ``clf``).
	    winsorize: Si ``True``, ajoute l'écrêtage ``Winsorizer`` en tête.

	Returns:
	    Pipeline ``[winsor?, scaler, clf]``.
	"""
	# Un pipeline enchaîne les étapes et se manipule comme un seul modèle.
	# En validation croisée, il réapprend bornes, moyennes et écarts-types sur chaque pli d'apprentissage :
	# le pli de validation n'influence donc jamais la préparation des données.
	# L'écrêtage est optionnel, pour que le notebook compare les scores avec et sans.
	steps = [("winsor", Winsorizer())] if winsorize else []
	# StandardScaler ramène chaque variable à une moyenne de 0 et un écart-type de 1.
	# L'écrêtage passe avant, sinon les valeurs extrêmes fausseraient la moyenne et l'écart-type.
	# Le nom "clf" donné au classifieur sert plus bas : "clf__C" désigne le paramètre C de l'étape clf.
	return Pipeline(steps + [("scaler", StandardScaler()), ("clf", clf)])


def get_models(winsorize: bool = True) -> dict:
	"""Construit les huit pipelines de classification du projet.

	Déséquilibre (≈ 19 % de bons vins) : ``class_weight='balanced'``
	quand le modèle le permet. k-NN et Naive Bayes n'ont pas ce réglage.

	Args:
	    winsorize: Transmis à ``make_pipeline``. ``False`` sert au
	        notebook pour comparer les scores sans écrêtage.

	Returns:
	    Dictionnaire qui associe un nom lisible à un pipeline non entraîné.
	"""
	# class_weight="balanced" donne à chaque classe un poids inverse de sa fréquence :
	# une erreur sur un bon vin (classe rare) coûte environ 4 fois plus cher qu'une erreur sur un autre vin.
	rs = RANDOM_STATE
	clfs = {
		# Frontière linéaire, sert de référence. max_iter est élevé pour laisser le calcul converger.
		"Régression logistique": LogisticRegression(max_iter=5000, class_weight="balanced"),
		# Vote des 15 vins les plus proches. Pas de class_weight possible avec ce modèle.
		"k-NN": KNeighborsClassifier(n_neighbors=15),
		# Suite de questions "variable <= seuil ?". Sans limite de profondeur, il apprend l'apprentissage par cœur.
		"Arbre de décision": DecisionTreeClassifier(class_weight="balanced", random_state=rs),
		# Suppose des variables gaussiennes et indépendantes dans chaque classe. Pas de class_weight non plus.
		"Naive Bayes": GaussianNB(),
		# Le noyau RBF (choix par défaut de SVC) permet une frontière courbe.
		# probability=True ajoute un calibrage interne pour obtenir predict_proba.
		# Conséquence : predict et "predict_proba >= 0.5" peuvent donner des réponses différentes.
		"SVM (RBF)": SVC(class_weight="balanced", probability=True, random_state=rs),
		# 400 arbres entraînés sur des tirages différents, dont on moyenne les probabilités.
		# "balanced_subsample" recalcule les poids des classes pour l'échantillon de chaque arbre.
		# n_jobs=-1 utilise tous les cœurs du processeur.
		"Random Forest": RandomForestClassifier(
			n_estimators=400, class_weight="balanced_subsample",
			random_state=rs, n_jobs=-1),
		# 200 petits arbres entraînés l'un après l'autre, chacun insistant sur les erreurs des précédents.
		"AdaBoost": AdaBoostClassifier(n_estimators=200, random_state=rs),
		# Trois modèles différents donnent leur avis, puis une régression logistique apprend à les combiner.
		"Stacking (kNN+SVM+NB puis LR)": StackingClassifier(
			estimators=[
				("knn", KNeighborsClassifier(n_neighbors=15)),
				("svm", SVC(probability=True, random_state=rs)),
				("nb", GaussianNB())],
			# cv=5 : le modèle final apprend sur des prédictions faites hors apprentissage par les trois premiers.
			# Sans cela, il ferait trop confiance à celui qui sur-apprend le plus.
			final_estimator=LogisticRegression(max_iter=5000, class_weight="balanced"), cv=5),
	}
	# Chaque classifieur est emballé dans son pipeline. On renvoie un dictionnaire nom -> pipeline.
	return {name: make_pipeline(clf, winsorize) for name, clf in clfs.items()}


# Les cinq modèles imposés par le sujet. Les trois autres sont des compléments.
REQUIRED = ["Régression logistique", "k-NN", "Arbre de décision", "Naive Bayes", "SVM (RBF)"]
"""Noms des cinq modèles imposés par le sujet."""

# Toutes les combinaisons de ces valeurs sont essayées, chacune sur 5 plis.
PARAM_GRIDS = {   # Grid Search (exhaustif)
	# C règle la régularisation : petit C, modèle plus contraint. l1 peut annuler des coefficients, l2 les réduit.
	# liblinear est un solveur qui accepte l1 et l2. 6 * 2 = 12 combinaisons.
	"Régression logistique": {
		"clf__C": [0.001, 0.01, 0.1, 1, 10, 100],
		"clf__penalty": ["l1", "l2"], "clf__solver": ["liblinear"]},
	# weights="distance" donne plus de poids aux voisins proches.
	# p=1 est la distance de Manhattan, p=2 la distance euclidienne. 7 * 2 * 2 = 28 combinaisons.
	"k-NN": {
		"clf__n_neighbors": [3, 5, 9, 15, 25, 41, 61],
		"clf__weights": ["uniform", "distance"], "clf__p": [1, 2]},
	# max_depth et min_samples_leaf freinent le sur-apprentissage. None signifie "sans limite".
	# criterion choisit la mesure d'impureté des nœuds. 8 * 5 * 2 = 80 combinaisons.
	"Arbre de décision": {
		"clf__max_depth": [3, 4, 5, 6, 8, 10, 15, None],
		"clf__min_samples_leaf": [1, 5, 10, 20, 40],
		"clf__criterion": ["gini", "entropy"]},
	# var_smoothing élargit un peu les gaussiennes pour la stabilité du calcul. 12 valeurs de 10^-12 à 10^-1.
	"Naive Bayes": {"clf__var_smoothing": np.logspace(-12, -1, 12)},
}
"""Grilles exhaustives pour Grid Search (LR, k-NN, arbre, Naive Bayes)."""

# Ici on décrit des lois. Le notebook y tire 40 combinaisons au hasard par modèle.
PARAM_DISTRIBUTIONS = {   # Random Search (aléatoire)
	# C : tolérance aux erreurs. gamma : portée d'un point, un grand gamma donne une frontière très découpée.
	# loguniform donne autant de chances à l'intervalle 0.01 à 0.1 qu'à l'intervalle 10 à 100.
	"SVM (RBF)": {"clf__C": loguniform(1e-2, 1e3), "clf__gamma": loguniform(1e-3, 1e1)},
	"Random Forest": {
		# Nombre d'arbres, de 200 à 799 (la borne haute de randint est exclue).
		"clf__n_estimators": randint(200, 800),
		# Une liste est tirée uniformément parmi ses éléments.
		"clf__max_depth": [None, 8, 12, 16, 24],
		# Nombre de variables candidates à chaque nœud : racine carrée, log2, ou la moitié.
		"clf__max_features": ["sqrt", "log2", 0.5],
		# Nombre minimal de vins dans une feuille, de 1 à 7.
		"clf__min_samples_leaf": randint(1, 8)},
	"AdaBoost": {
		"clf__n_estimators": randint(50, 600),
		# Poids donné à chaque nouvel arbre : plus il est petit, plus il faut d'arbres.
		"clf__learning_rate": loguniform(1e-2, 2e0)},
}
"""Lois de tirage pour Random Search (SVM, Random Forest, AdaBoost)."""


def evaluate(model, X, y, threshold: float = 0.5) -> dict:
	"""Évalue un modèle déjà entraîné, avec un seuil de décision donné.

	La prédiction compare ``P(bon vin)`` au seuil, au lieu du 0.5
	implicite de ``predict``. L'AUC se calcule sur les probabilités
	et ne dépend donc pas du seuil.

	Args:
	    model: Estimateur exposant ``predict_proba``.
	    X: Variables d'entrée.
	    y: Cible binaire vraie.
	    threshold: Seuil de décision. Défaut : 0.5.

	Returns:
	    Dictionnaire avec ``accuracy``, ``precision``, ``recall``,
	    ``f1``, ``roc_auc``, ``tn``, ``fp``, ``fn`` et ``tp``.
	"""
	# predict_proba renvoie deux colonnes : P(classe 0) et P(classe 1). On garde la seconde, P(bon vin).
	proba = model.predict_proba(X)[:, 1]
	# On applique notre propre seuil, au lieu du 0.5 implicite de predict.
	pred = (proba >= threshold).astype(int)
	# La matrice de confusion 2 * 2, mise à plat, se lit dans l'ordre :
	# vrais négatifs, faux positifs, faux négatifs, vrais positifs.
	# labels=[0, 1] garantit une matrice 2 * 2 même si une classe manque.
	tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
	# zero_division=0 : un score impossible à calculer (aucun vin prédit bon) vaut 0, sans avertissement.
	return {
		# Part de réponses justes. Trompeuse ici : répondre toujours "pas bon" donne déjà 81%.
		"accuracy": accuracy_score(y, pred),
		# Parmi les vins annoncés bons, la part qui l'est vraiment : tp / (tp + fp).
		"precision": precision_score(y, pred, zero_division=0),
		# Parmi les vrais bons vins, la part retrouvée : tp / (tp + fn).
		"recall": recall_score(y, pred, zero_division=0),
		# Moyenne harmonique de la précision et du rappel : basse dès que l'un des deux est bas.
		"f1": f1_score(y, pred, zero_division=0),
		# Probabilité qu'un bon vin pris au hasard reçoive un score plus haut qu'un autre vin.
		# Se calcule sur les probabilités, donc ne dépend pas du seuil.
		"roc_auc": roc_auc_score(y, proba),
		"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def best_threshold(y, proba, grid=np.linspace(0.05, 0.95, 91)) -> tuple[float, float]:
	"""Choisit le seuil qui maximise le F1.

	À appliquer sur des probabilités hors-échantillon (validation
	croisée), jamais sur les prédictions du modèle sur ses propres
	vins d'apprentissage. En cas d'égalité, le seuil le plus bas est retenu.

	Args:
	    y: Cible binaire vraie.
	    proba: Probabilités ``P(bon vin)``, même longueur que ``y``.
	    grid: Seuils candidats. Défaut : 91 valeurs de 0.05 à 0.95.

	Returns:
	    Tuple ``(seuil, F1 obtenu avec ce seuil)``, en ``float`` Python.
	"""
	# La grille contient 91 seuils, de 0.05 à 0.95 par pas de 0.01. On calcule le F1 obtenu avec chacun.
	f1s = [f1_score(y, proba >= t, zero_division=0) for t in grid]
	# argmax donne la position du meilleur F1 (la première en cas d'égalité, donc le seuil le plus bas).
	i = int(np.argmax(f1s))
	# On renvoie le seuil et son F1, convertis en float Python pour pouvoir les écrire en JSON.
	return float(grid[i]), float(f1s[i])
