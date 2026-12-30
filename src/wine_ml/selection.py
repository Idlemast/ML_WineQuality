"""Sélection de variables : filtres, wrapper et méthodes embarquées (cf. cours, chap. I)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, chi2, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from . import config


# --- Famille 1 : les filtres. Ils notent chaque variable seule, sans entraîner de modèle de prédiction. ---
def filter_scores(X: pd.DataFrame, y) -> pd.DataFrame:
	# Pearson : lien linéaire entre la variable et la cible, de -1 à +1.
	# corrcoef renvoie une matrice 2 * 2, la case [0, 1] est la corrélation entre les deux.
	pearson = X.apply(lambda c: np.corrcoef(c, y)[0, 1])
	# ANOVA F : l'écart entre les moyennes des deux classes, rapporté à la dispersion dans chaque classe.
	# La fonction renvoie aussi les p-valeurs, ignorées avec "_".
	f_stat, _ = f_classif(X, y)
	# Le chi² exige des valeurs positives ou nulles, d'où la mise à l'échelle entre 0 et 1.
	chi, _ = chi2(MinMaxScaler().fit_transform(X), y)   # chi² : valeurs >= 0
	# Information mutuelle : capte aussi les liens non linéaires. Le calcul contient un tirage aléatoire, d'où la graine.
	mi = mutual_info_classif(X, y, random_state=config.RANDOM_STATE)
	# Un tableau avec une ligne par variable. pearson_abs sert au classement :
	# une corrélation de -0.30 est plus utile qu'une corrélation de +0.05.
	return pd.DataFrame({
		"pearson": pearson, "pearson_abs": pearson.abs(), "anova_f": f_stat,
		"chi2": chi, "mutual_info": mi}, index=X.columns)


# --- Famille 2 : le wrapper. Il entraîne un modèle plusieurs fois pour trier les variables. ---
def rfe_ranking(X: pd.DataFrame, y, n_features: int) -> pd.Series:
	# RFE entraîne la régression, retire la variable au plus petit coefficient, puis recommence
	# jusqu'à n'avoir plus que n_features variables.
	# La standardisation est nécessaire : sans elle, les coefficients ne sont pas comparables entre eux.
	rfe = RFE(
		LogisticRegression(max_iter=5000, class_weight="balanced"),
		n_features_to_select=n_features).fit(StandardScaler().fit_transform(X), y)
	# Rang 1 : variable gardée. Rang 2 : dernière éliminée. Le plus grand rang est la première éliminée.
	return pd.Series(rfe.ranking_, index=X.columns, name="rfe_rank")


# --- Famille 3 : les méthodes embarquées. La sélection se fait pendant l'entraînement du modèle. ---
def l1_coefficients(X: pd.DataFrame, y, C: float = 0.01) -> pd.Series:
	# La pénalité L1 met à zéro les coefficients peu utiles. C = 0.01 est une forte pénalité, donc peu de survivants.
	lr = LogisticRegression(penalty="l1", solver="liblinear", C=C, class_weight="balanced")
	lr.fit(StandardScaler().fit_transform(X), y)
	# coef_[0] contient un coefficient par variable. Seule la taille compte ici, on prend donc la valeur absolue.
	return pd.Series(np.abs(lr.coef_[0]), index=X.columns, name="l1_abs_coef")


def rf_importance(X: pd.DataFrame, y) -> pd.Series:
	# Importance d'une variable : baisse moyenne d'impureté qu'elle apporte dans les 300 arbres. Le total vaut 1.
	# Pas de standardisation : un arbre compare chaque variable à un seuil, l'échelle ne change rien.
	rf = RandomForestClassifier(n_estimators=300, random_state=config.RANDOM_STATE, n_jobs=-1)
	rf.fit(X, y)
	return pd.Series(rf.feature_importances_, index=X.columns, name="rf_importance")


# --- Le vote : les 7 méthodes ont des unités différentes, on compare donc leurs classements. ---
def consensus_selection(X: pd.DataFrame, y, k: int) -> tuple[list[str], pd.DataFrame]:
	"""Une variable gagne un point par méthode qui la classe dans son top-k."""
	# On rassemble tous les scores dans un seul tableau, une colonne par méthode.
	s = filter_scores(X, y)
	s["rfe_rank"] = rfe_ranking(X, y, k)
	s["l1_abs_coef"] = l1_coefficients(X, y)
	s["rf_importance"] = rf_importance(X, y)
	# Pour ces six méthodes, un grand score est un bon score.
	methods = ["pearson_abs", "anova_f", "chi2", "mutual_info", "l1_abs_coef", "rf_importance"]
	# rank(ascending=False) donne le rang 1 au plus grand score. La case vaut True si la variable est dans les k premières.
	# Les variables à égalité reçoivent leur rang moyen : les coefficients L1 nuls ne gagnent donc pas de vote ici.
	votes = pd.DataFrame({m: s[m].rank(ascending=False) <= k for m in methods})
	# RFE se lit à l'envers : c'est le rang 1 qui signifie "gardée".
	votes["rfe"] = s["rfe_rank"] == 1
	# True compte pour 1 : la somme sur la ligne (axis=1) donne le nombre de votes, de 0 à 7.
	s["votes"] = votes.sum(axis=1)
	# Tri par nombre de votes. L'information mutuelle départage les égalités.
	s = s.sort_values(["votes", "mutual_info"], ascending=False)
	# On renvoie les k noms retenus et le tableau complet des scores.
	return list(s.index[:k]), s
