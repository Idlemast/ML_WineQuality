"""Traitement des valeurs aberrantes.

Fournit un diagnostic IQR (sans modifier les données) et un
``Winsorizer`` compatible scikit-learn, qui écrête les extrêmes
sans fuite d'information entre apprentissage et test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
# Ces deux classes de base rendent notre transformation compatible avec les pipelines scikit-learn :
# BaseEstimator fournit get_params / set_params, TransformerMixin fournit fit_transform.
from sklearn.base import BaseEstimator, TransformerMixin


def iqr_outliers(X: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
	"""Repère les valeurs hors de l'intervalle interquartile.

	Ne corrige rien : le masque sert au diagnostic dans le notebook.
	Le calcul se fait colonne par colonne. ``k = 1.5`` est la règle
	habituelle (moustaches d'un boxplot) ; ``k = 3`` ne garde que
	les cas extrêmes.

	Args:
	    X: Tableau numérique, une colonne par variable.
	    k: Multiplicateur de l'IQR. Défaut : 1.5.

	Returns:
	    DataFrame booléen de même forme que ``X``. ``True`` si la
	    valeur est hors de ``[Q1 - k·IQR, Q3 + k·IQR]``.
	"""
	# Cette fonction repère les valeurs aberrantes, elle ne les corrige pas. Elle sert au diagnostic dans le notebook.
	# Q1 : 25% des valeurs sont en dessous. Q3 : 75% des valeurs sont en dessous. Le calcul se fait colonne par colonne.
	q1, q3 = X.quantile(0.25), X.quantile(0.75)
	# L'écart interquartile (IQR) est la largeur de la moitié centrale des valeurs.
	iqr = q3 - q1
	# True si la valeur est trop basse OU trop haute. Le symbole | est le "ou" appliqué case par case.
	# k = 1.5 est la règle habituelle, la même que les moustaches d'un boxplot. k = 3 ne garde que les cas extrêmes.
	return (X < q1 - k * iqr) | (X > q3 + k * iqr)


class Winsorizer(BaseEstimator, TransformerMixin):
	"""Écrête chaque variable entre ses quantiles ``lower`` et ``upper``.

	Les bornes sont apprises sur l'apprentissage (``fit``) puis appliquées
	telles quelles au test : pas de fuite d'information. On garde toutes
	les lignes (pas de suppression) mais on limite l'influence des
	valeurs extrêmes.

	Attributes:
	    lower: Quantile bas utilisé à l'apprentissage.
	    upper: Quantile haut utilisé à l'apprentissage.
	    low_: Bornes basses apprises, une par colonne.
	    high_: Bornes hautes apprises, une par colonne.
	"""

	def __init__(self, lower: float = 0.01, upper: float = 0.99):
		"""Enregistre les quantiles d'écrêtage, sans calcul.

		Args:
		    lower: Quantile bas, dans ``[0, 1]``. Défaut : 0.01.
		    upper: Quantile haut, dans ``[0, 1]``. Défaut : 0.99.
		"""
		# Le constructeur range seulement les réglages, sans calcul : scikit-learn l'exige pour pouvoir cloner l'objet.
		self.lower = lower
		self.upper = upper

	def fit(self, X, y=None):
		"""Apprend les bornes d'écrêtage sur les données d'apprentissage.

		Args:
		    X: Tableau ou DataFrame, une ligne par vin.
		    y: Ignoré. Présent parce que le pipeline le transmet.

		Returns:
		    ``self``, pour enchaîner ``fit`` puis ``transform``.
		"""
		# y n'est pas utilisé, mais le pipeline le transmet à chaque étape : il faut donc l'accepter.
		# On convertit en tableau numpy de nombres décimaux, que l'entrée soit un DataFrame ou un tableau.
		X = np.asarray(X, dtype=float)
		# axis=0 calcule un quantile par colonne : low_ et high_ contiennent donc une borne par variable.
		# Le tiret bas final signale, par convention scikit-learn, une valeur apprise pendant fit.
		self.low_ = np.quantile(X, self.lower, axis=0)
		self.high_ = np.quantile(X, self.upper, axis=0)
		# Renvoyer self permet d'enchaîner : Winsorizer().fit(X).transform(X).
		return self

	def transform(self, X):
		"""Écrête ``X`` avec les bornes apprises dans ``fit``.

		Les bornes ne sont jamais recalculées sur les données reçues ici,
		ce qui évite une fuite d'information vers le test.

		Args:
		    X: Tableau ou DataFrame à transformer.

		Returns:
		    Tableau numpy de même forme, valeurs ramenées dans ``[low_, high_]``.
		"""
		# np.clip remonte à low_ ce qui est plus petit et rabaisse à high_ ce qui est plus grand.
		# Les autres valeurs ne changent pas. Les bornes viennent de fit, jamais des données reçues ici.
		return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

	def get_feature_names_out(self, input_features=None):
		"""Renvoie les noms de colonnes, inchangés par l'écrêtage.

		Args:
		    input_features: Noms des colonnes d'entrée, ou ``None``.

		Returns:
		    ``input_features`` tel quel : aucune colonne n'est ajoutée ni retirée.
		"""
		# La transformation n'ajoute ni ne retire de colonne, les noms de sortie sont donc ceux d'entrée.
		return input_features
