"""Constantes du projet."""
# Tout ce qui est fixé une fois pour toutes vit ici. Les autres modules lisent ces valeurs
# au lieu de les réécrire, donc un changement se fait à un seul endroit.

# Path gère les chemins de la même façon sous Windows, macOS et Linux.
from pathlib import Path

# --- Chemins ---

# __file__ vaut .../src/wine_ml/config.py. parents[0] est wine_ml, parents[1] est src,
# parents[2] est la racine du projet. Le code marche donc depuis n'importe quel dossier de lancement.
ROOT = Path(__file__).resolve().parents[2]
# Dossier des données d'origine, jamais modifiées par le code.
RAW_DIR = ROOT / "data" / "raw"
# Les deux fichiers UCI : 1599 vins rouges et 4898 vins blancs.
RED_FILE = RAW_DIR / "winequality-red.csv"
WHITE_FILE = RAW_DIR / "winequality-white.csv"
# Le modèle entraîné : écrit par train.py, relu par predict.py et donc par l'application.
MODELS_DIR = ROOT / "models"
MODEL_FILE = MODELS_DIR / "model.joblib"
# Dossier où le notebook enregistre ses graphiques.
FIGURES_DIR = ROOT / "reports" / "figures"

# --- Colonnes ---

# Les 11 mesures chimiques, écrites exactement comme dans l'en-tête des CSV.
PHYSICO_CHEMICAL = [
	"fixed acidity", "volatile acidity", "citric acid", "residual sugar", "chlorides",
	"free sulfur dioxide", "total sulfur dioxide", "density", "pH", "sulphates", "alcohol",
]
# La seule variable catégorielle. Elle n'existe pas dans les CSV, data.load_raw() l'ajoute.
CATEGORICAL = ["type"]          # "red" / "white"
# La colonne à prédire, avant sa transformation en 0 ou 1.
TARGET_RAW = "quality"          # note de 0 à 10
# À partir de cette note, le vin est compté comme bon (7 est inclus).
GOOD_THRESHOLD = 7              # consigne : qualité >= 7 -> bon vin

# --- Protocole ---

# 20% des vins sont réservés au test final.
TEST_SIZE = 0.2
# Graine des tirages aléatoires. La valeur 42 n'a rien de spécial : la fixer rend les résultats reproductibles.
RANDOM_STATE = 42
