"""Chargement, nettoyage, encodage et découpage des données.

Lit les deux CSV UCI, fusionne rouge et blanc, supprime les doublons,
encode la couleur, construit la cible binaire et découpe le jeu
en apprentissage / test de façon stratifiée.
"""
# Les annotations de type ne sont pas évaluées à l'exécution : "list[str]" est accepté sur d'anciennes versions de Python.
from __future__ import annotations

# pandas manipule les tableaux (DataFrame) et les colonnes (Series).
import pandas as pd
# Fonction de scikit-learn qui sépare les données en apprentissage et test.
from sklearn.model_selection import train_test_split

# Import relatif : config.py se trouve dans le même package.
from . import config


def load_raw() -> pd.DataFrame:
	"""Concatène vins rouges et blancs, avec une variable catégorielle ``type``.

	Returns:
	    DataFrame de 6497 lignes (1599 rouges + 4898 blancs) avec les
	    11 mesures, la note ``quality`` et la colonne ``type``.
	"""
	# Les CSV d'UCI séparent les colonnes par des points-virgules, d'où sep=";".
	# assign ajoute une colonne "type" remplie de la même valeur sur toutes les lignes.
	# Sans elle, la couleur du vin serait perdue après la fusion.
	red = pd.read_csv(config.RED_FILE, sep=";").assign(type="red")
	white = pd.read_csv(config.WHITE_FILE, sep=";").assign(type="white")
	# concat empile les deux tableaux. ignore_index renumérote les lignes de 0 à 6496 :
	# sinon les numéros 0 à 1598 existeraient deux fois.
	return pd.concat([red, white], ignore_index=True)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
	"""Supprime les lignes strictement identiques.

	Les doublons exacts gonfleraient artificiellement le score si une copie
	tombait dans l'apprentissage et l'autre dans le test. Sur ce jeu,
	1177 lignes partent et il en reste 5320.

	Args:
	    df: Tableau brut, éventuellement avec des doublons.

	Returns:
	    Copie sans doublons, index renuméroté à partir de 0.
	"""
	# drop_duplicates garde la première copie de chaque ligne et compare toutes les colonnes, note et type compris.
	# Sur ce jeu, 1177 lignes partent et il en reste 5320.
	# reset_index(drop=True) renumérote les lignes et jette l'ancienne numérotation.
	return df.drop_duplicates().reset_index(drop=True)


def encode(df: pd.DataFrame) -> pd.DataFrame:
	"""Encode ``type`` en une colonne binaire ``is_red``.

	Deux modalités suffisent : une seconde colonne ``is_white`` vaudrait
	toujours ``1 - is_red``. Le tableau d'entrée n'est pas modifié.

	Args:
	    df: Tableau contenant une colonne ``type`` (``red`` / ``white``).

	Returns:
	    Copie du tableau, sans ``type``, avec ``is_red`` (1 = rouge, 0 = blanc).
	"""
	# On travaille sur une copie pour ne pas modifier le tableau de l'appelant.
	out = df.copy()
	# pop retire la colonne "type" et la renvoie. La comparaison donne True / False, astype(int) en fait 1 / 0.
	# Une seconde colonne is_white serait inutile, elle vaudrait toujours 1 - is_red.
	out["is_red"] = (out.pop("type") == "red").astype(int)
	return out


def make_target(quality) -> pd.Series:
	"""Transforme les notes en cible binaire.

	Un vin est bon (1) si sa note est supérieure ou égale à
	``config.GOOD_THRESHOLD`` (7), sinon 0. Accepte une Series ou une liste.

	Args:
	    quality: Notes de qualité, typiquement la colonne ``quality``.

	Returns:
	    Series d'entiers 0/1 nommée ``good``.
	"""
	# Transforme les notes en cible binaire : 1 si la note est >= 7, sinon 0.
	# pd.Series(...) accepte aussi une simple liste, ce qui sert dans les tests.
	# rename donne le nom "good" à la colonne obtenue.
	return (pd.Series(quality) >= config.GOOD_THRESHOLD).astype(int).rename("good")


def feature_columns() -> list[str]:
	"""Renvoie les 12 variables d'entrée du modèle.

	Returns:
	    Les 11 mesures physico-chimiques, puis ``is_red``.
	"""
	# Les 12 variables d'entrée : les 11 mesures chimiques puis la couleur encodée.
	return config.PHYSICO_CHEMICAL + ["is_red"]


def prepare(dedup: bool = True):
	"""Construit ``X`` et ``y`` après chargement, nettoyage et encodage.

	Args:
	    dedup: Si ``True`` (défaut), supprime les doublons. ``False`` sert
	        au notebook pour mesurer leur effet sur le score.

	Returns:
	    Tuple ``(X, y)`` : ``X`` a 12 colonnes, ``y`` vaut 1 pour un bon vin.
	    La note brute n'est pas dans ``X``.
	"""
	# 1. Lire les deux fichiers.
	df = load_raw()
	# 2. Supprimer les doublons. L'option dedup=False sert au notebook, pour mesurer leur effet sur le score.
	if dedup:
		df = remove_duplicates(df)
	# 3. Remplacer le texte "red" / "white" par 1 / 0.
	df = encode(df)
	# 4. Séparer les entrées X de la cible y. La colonne quality ne va pas dans X :
	#    le modèle aurait la réponse sous les yeux.
	#    .values convertit la cible en tableau numpy, sans index pandas.
	return df[feature_columns()], make_target(df[config.TARGET_RAW]).values


def split(X, y):
	"""Découpe le jeu en apprentissage et test, de façon stratifiée.

	Le test (20 %) est mis de côté et utilisé une seule fois. La
	stratification conserve la part de bons vins (~19 %) dans les deux
	parties. La graine ``config.RANDOM_STATE`` rend le découpage reproductible.

	Args:
	    X: Variables d'entrée.
	    y: Cible binaire.

	Returns:
	    Tuple ``(X_train, X_test, y_train, y_test)``.
	"""
	# stratify=y garde la même part de bons vins (19%) dans les deux parties.
	# random_state fixe le tirage : tous les scripts obtiennent exactement les mêmes vins de test.
	# L'ordre de retour est X_apprentissage, X_test, y_apprentissage, y_test.
	return train_test_split(
		X, y, test_size=config.TEST_SIZE, stratify=y,
		random_state=config.RANDOM_STATE)
