"""Constantes du projet."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
RED_FILE = RAW_DIR / "winequality-red.csv"
WHITE_FILE = RAW_DIR / "winequality-white.csv"
MODELS_DIR = ROOT / "models"
MODEL_FILE = MODELS_DIR / "model.joblib"
FIGURES_DIR = ROOT / "reports" / "figures"

PHYSICO_CHEMICAL = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar", "chlorides",
    "free sulfur dioxide", "total sulfur dioxide", "density", "pH", "sulphates", "alcohol",
]
CATEGORICAL = ["type"]          # "red" / "white"
TARGET_RAW = "quality"          # note de 0 à 10
GOOD_THRESHOLD = 7              # consigne : qualité >= 7 -> bon vin

TEST_SIZE = 0.2
RANDOM_STATE = 42
