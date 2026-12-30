"""Chargement, nettoyage, encodage et découpage des données."""
# Les annotations de type ne sont pas évaluées à l'exécution : "list[str]" est accepté sur d'anciennes versions de Python.
from __future__ import annotations

# pandas manipule les tableaux (DataFrame) et les colonnes (Series).
import pandas as pd
# Fonction de scikit-learn qui sépare les données en apprentissage et test.
from sklearn.model_selection import train_test_split

# Import relatif : config.py se trouve dans le même package.
from . import config


def load_raw() -> pd.DataFrame:
	"""Concatène vins rouges et blancs, avec une variable catégorielle `type`."""
	# Les CSV d'UCI séparent les colonnes par des points-virgules, d'où sep=";".
	# assign ajoute une colonne "type" remplie de la même valeur sur toutes les lignes.
	# Sans elle, la couleur du vin serait perdue après la fusion.
	red = pd.read_csv(config.RED_FILE, sep=";").assign(type="red")
	white = pd.read_csv(config.WHITE_FILE, sep=";").assign(type="white")
	# concat empile les deux tableaux. ignore_index renumérote les lignes de 0 à 6496 :
	# sinon les numéros 0 à 1598 existeraient deux fois.
	return pd.concat([red, white], ignore_index=True)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
	"""Les doublons exacts gonfleraient artificiellement le score si une copie
    tombait dans l'apprentissage et l'autre dans le test."""
	# drop_duplicates garde la première copie de chaque ligne et compare toutes les colonnes, note et type compris.
	# Sur ce jeu, 1177 lignes partent et il en reste 5320.
	# reset_index(drop=True) renumérote les lignes et jette l'ancienne numérotation.
	return df.drop_duplicates().reset_index(drop=True)


def encode(df: pd.DataFrame) -> pd.DataFrame:
	"""Encodage one-hot de `type` (2 modalités -> une seule colonne binaire is_red)."""
	# On travaille sur une copie pour ne pas modifier le tableau de l'appelant.
	out = df.copy()
	# pop retire la colonne "type" et la renvoie. La comparaison donne True / False, astype(int) en fait 1 / 0.
	# Une seconde colonne is_white serait inutile, elle vaudrait toujours 1 - is_red.
	out["is_red"] = (out.pop("type") == "red").astype(int)
	return out


def make_target(quality) -> pd.Series:
	# Transforme les notes en cible binaire : 1 si la note est >= 7, sinon 0.
	# pd.Series(...) accepte aussi une simple liste, ce qui sert dans les tests.
	# rename donne le nom "good" à la colonne obtenue.
	return (pd.Series(quality) >= config.GOOD_THRESHOLD).astype(int).rename("good")


def feature_columns() -> list[str]:
	# Les 12 variables d'entrée : les 11 mesures chimiques puis la couleur encodée.
	return config.PHYSICO_CHEMICAL + ["is_red"]


def prepare(dedup: bool = True):
	"""Retourne X (12 variables) et y (1 = bon vin) après nettoyage et encodage."""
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
	"""Découpage stratifié 80 / 20 : le test est mis de côté et utilisé une seule fois."""
	# stratify=y garde la même part de bons vins (19%) dans les deux parties.
	# random_state fixe le tirage : tous les scripts obtiennent exactement les mêmes vins de test.
	# L'ordre de retour est X_apprentissage, X_test, y_apprentissage, y_test.
	return train_test_split(
		X, y, test_size=config.TEST_SIZE, stratify=y,
		random_state=config.RANDOM_STATE)
