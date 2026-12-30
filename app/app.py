"""Application web : le vin est-il bon (qualité ≥ 7) ?

Lancer :  streamlit run app/app.py

Streamlit réexécute ce fichier de haut en bas à chaque champ modifié.
Le formulaire recueille les 11 mesures et le type de vin, puis
``predict_wine`` affiche le verdict et la probabilité.
"""
# Principe de Streamlit : ce fichier est réexécuté en entier, de haut en bas, à chaque champ modifié.
import sys
from pathlib import Path

# Ajoute le dossier src/ aux emplacements où Python cherche les modules, pour trouver wine_ml sans l'installer.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# "noqa: E402" dit au vérificateur de style d'accepter ces imports placés après du code.
import streamlit as st  # noqa: E402

from wine_ml.predict import load_bundle, predict_wine  # noqa: E402

# Traduction des noms de colonnes en libellés lisibles, avec leur unité.
LABELS = {
	"fixed acidity": "Acidité fixe (g/L acide tartrique)",
	"volatile acidity": "Acidité volatile (g/L acide acétique)",
	"citric acid": "Acide citrique (g/L)",
	"residual sugar": "Sucre résiduel (g/L)",
	"chlorides": "Chlorures (g/L NaCl)",
	"free sulfur dioxide": "SO₂ libre (mg/L)",
	"total sulfur dioxide": "SO₂ total (mg/L)",
	"density": "Densité (g/cm³)",
	"pH": "pH",
	"sulphates": "Sulfates (g/L)",
	"alcohol": "Alcool (% vol.)",
}
"""Libellés affichés pour chaque mesure physico-chimique."""

# --- En-tête de la page ---
st.set_page_config(page_title="Qualité du vin", layout="centered")
st.title("Ce vin est-il bon ?")
st.caption("Prédiction « qualité ≥ 7 » à partir des mesures physico-chimiques (UCI Wine Quality).")

# Le modèle vient du cache de load_bundle : le fichier n'est lu qu'au premier passage.
bundle = load_bundle()
# Pour chaque variable : (minimum, médiane, maximum) observés dans les données.
ranges = bundle["feature_ranges"]

# --- Formulaire de saisie ---
# Le code manipule "white" / "red", format_func affiche "Blanc" / "Rouge" à l'écran.
wine_type = st.radio(
	"Type", ["white", "red"], horizontal=True,
	format_func=lambda t: "Blanc" if t == "white" else "Rouge")
# Ce dictionnaire recueille toutes les saisies, puis part tel quel dans predict_wine.
values = {"type": wine_type}
cols = st.columns(2)
# Un champ par mesure. is_red est exclu, car le bouton radio le remplace.
for i, feat in enumerate([f for f in bundle["features"] if f != "is_red"]):
	lo, med, hi = ranges[feat]
	# Pas des boutons + et - : très fin pour la densité (tout se joue après la virgule),
	# fin pour les petites mesures, 0.1 pour les autres. "lo" n'est pas utilisé.
	step = 0.0001 if feat == "density" else (0.001 if hi < 2 else 0.1)
	# i % 2 vaut 0 puis 1 : les champs alternent entre la colonne de gauche et celle de droite.
	# Valeurs acceptées : de 0 à 1,5 fois le maximum observé. Valeur de départ : la médiane.
	values[feat] = cols[i % 2].number_input(
		LABELS.get(feat, feat), min_value=0.0, max_value=float(hi) * 1.5,
		value=float(med), step=step,
		format="%.4f" if feat == "density" else "%.3f")

# --- Résultat, recalculé à chaque modification d'un champ ---
res = predict_wine(values)
st.divider()
c1, c2 = st.columns(2)
c1.metric("Prédiction", "Bon vin 🍷" if res["is_good"] else "Pas bon")
# ":.1%" transforme 0.663 en 66.3%. Le texte de help s'affiche au survol et explique le seuil.
c2.metric(
	"Probabilité d'être bon", f"{res['proba_good']:.1%}",
	help=f"Seuil de décision : {res['threshold']:.2f}, choisi pour maximiser le F1 en validation croisée.")
# Barre de progression. min(..., 1.0) est une sécurité, st.progress refuse une valeur supérieure à 1.
st.progress(min(res["proba_good"], 1.0))

# --- Détails, repliés par défaut ---
with st.expander("Détails du modèle"):
	st.write(f"**Modèle :** {bundle['model_name']}")
	st.write(f"**AUC validation croisée :** {bundle['cv_auc']:.3f}")
	# Scores du test enregistrés à l'entraînement, arrondis à 3 décimales.
	st.json({k: round(v, 3) for k, v in bundle["test_metrics"].items()})
