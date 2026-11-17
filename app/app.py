"""Application web : le vin est-il bon (qualité ≥ 7) ?

Lancer :  streamlit run app/app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402

from wine_ml.predict import load_bundle, predict_wine  # noqa: E402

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

st.set_page_config(page_title="Qualité du vin", layout="centered")
st.title("Ce vin est-il bon ?")
st.caption("Prédiction « qualité ≥ 7 » à partir des mesures physico-chimiques (UCI Wine Quality).")

bundle = load_bundle()
ranges = bundle["feature_ranges"]

wine_type = st.radio("Type", ["white", "red"], horizontal=True,
                     format_func=lambda t: "Blanc" if t == "white" else "Rouge")
values = {"type": wine_type}
cols = st.columns(2)
for i, feat in enumerate([f for f in bundle["features"] if f != "is_red"]):
    lo, med, hi = ranges[feat]
    step = 0.0001 if feat == "density" else (0.001 if hi < 2 else 0.1)
    values[feat] = cols[i % 2].number_input(LABELS.get(feat, feat), min_value=0.0, max_value=float(hi) * 1.5,
                                            value=float(med), step=step,
                                            format="%.4f" if feat == "density" else "%.3f")

res = predict_wine(values)
st.divider()
c1, c2 = st.columns(2)
c1.metric("Prédiction", "Bon vin 🍷" if res["is_good"] else "Pas bon")
c2.metric("Probabilité d'être bon", f"{res['proba_good']:.1%}",
          help=f"Seuil de décision : {res['threshold']:.2f}, choisi pour maximiser le F1 en validation croisée.")
st.progress(min(res["proba_good"], 1.0))

with st.expander("Détails du modèle"):
    st.write(f"**Modèle :** {bundle['model_name']}")
    st.write(f"**AUC validation croisée :** {bundle['cv_auc']:.3f}")
    st.json({k: round(v, 3) for k, v in bundle["test_metrics"].items()})
