# Classification de la qualité du vin

Projet 2 de Machine Learning I, Efrei Paris, 2026-2027.

Ce projet prédit si un vin est **bon (note ≥ 7/10)** à partir de 11 mesures physico-chimiques et de sa couleur. Les données sont celles d'UCI *Wine Quality* : vinhos verdes portugais, 1599 rouges et 4898 blancs.

## Résultats

Modèle final : **Random Forest** (720 arbres, `max_features = √p`), seuil de décision 0,30. Les scores ci-dessous sont mesurés sur le **jeu de test** (1064 vins jamais vus) :

| AUC | F1 | Rappel | Précision | Accuracy |
|---|---|---|---|---|
| **0,880** | **0,610** | 0,693 | 0,545 | 0,832 |

Sur 202 bons vins, le modèle en retrouve 140 et donne 117 fausses alertes sur 862 vins moyens.

| Modèle (optimisé, seuil réglé) | AUC test | F1 test |
|---|---|---|
| Random Forest | **0,880** | **0,610** |
| k-NN (k = 41, pondéré) | 0,859 | 0,570 |
| SVM RBF | 0,849 | 0,583 |
| Stacking kNN + SVM + NB puis LR | 0,846 | 0,549 |
| AdaBoost | 0,824 | 0,541 |
| Régression logistique | 0,819 | 0,522 |
| Arbre de décision (profondeur 4) | 0,794 | 0,504 |
| Naive Bayes | 0,766 | 0,473 |

**Points clés :**

- **Doublons.** Le jeu contient 1177 doublons exacts (18 %). En les gardant, 30 % des vins de test auraient une copie en apprentissage et l'AUC passerait artificiellement de 0,86 à 0,93. Ils sont supprimés avant le découpage.
- **Déséquilibre.** Les bons vins ne représentent que 19 % du jeu, donc on évalue au F1 et à l'AUC plutôt qu'à l'accuracy. On utilise `class_weight="balanced"`, puis on choisit le seuil sur des prédictions hors-échantillon : pour la Random Forest, le F1 en validation croisée passe de 0,45 à 0,56.
- **Variables.** L'alcool domine (r = +0,42 ; le mélanger fait perdre 0,13 d'AUC), suivi de l'acidité volatile et des chlorures. Sept méthodes de sélection ont été comparées, mais **l'AUC est la meilleure avec les 12 variables** : on les garde toutes.
- **Biais/variance.** La régression logistique et Naive Bayes sont limités par leur biais (AUC train ≈ AUC CV). L'arbre seul sur-apprend (AUC 1,0 en apprentissage contre 0,65 en CV ; une profondeur de 4 le corrige). La Random Forest combine un faible biais et une variance réduite par le bagging.

![Validation croisée vs test](reports/figures/cv_vs_test.png)

## Démarche

1. **Prétraitement.** Pas de valeur manquante ; suppression des doublons ; valeurs hors IQR (21 % des vins, surtout des rouges) écrêtées aux quantiles 1-99 % appris sur l'apprentissage ; `type` encodé en one-hot (`is_red`) ; cible = qualité ≥ 7 ; découpage stratifié 80/20.
2. **Analyse.** Histogrammes et boxplots par classe, matrice de corrélation, redondances (densité et alcool, SO₂ libre et total).
3. **Sélection de variables.** Pearson, ANOVA F, χ², information mutuelle, RFE, régression logistique L1, importance Random Forest, puis vote et courbe AUC selon le nombre de variables.
4. **Modèles.** Régression logistique, k-NN, arbre de décision, Naive Bayes, SVM RBF, plus Random Forest, AdaBoost et Stacking.
5. **Évaluation.** Accuracy, précision, rappel, F1, matrices de confusion, courbes ROC et précision-rappel, courbes d'apprentissage et de validation.
6. **Optimisation.** Grid Search pour LR, k-NN, arbre et NB ; Random Search pour SVM, RF et AdaBoost ; validation croisée stratifiée à 5 plis, critère AUC ; réglage du seuil de décision.

Le détail se trouve dans le [notebook](notebooks/projet_qualite_vin.ipynb) (exécuté) et dans le [rapport technique](reports/rapport_technique.md).

## Structure

```
├── notebooks/projet_qualite_vin.ipynb   # analyse complète (livrable principal)
├── reports/
│   ├── rapport_technique.md             # rapport (livrable)
│   ├── figures/
│   └── cv_results.csv, tuning_results.csv, test_results.csv
├── src/wine_ml/
│   ├── config.py         # chemins, seuil qualité ≥ 7, graine
│   ├── data.py           # chargement rouge + blanc, doublons, encodage, split stratifié
│   ├── preprocessing.py  # détection IQR, Winsorizer (écrêtage sans fuite)
│   ├── selection.py      # filtres, RFE, L1, importance RF, vote
│   ├── modeling.py       # modèles, grilles, métriques, choix du seuil
│   ├── train.py          # entraîne et sauvegarde le modèle final
│   └── predict.py        # prédiction pour un vin
├── app/app.py            # application web Streamlit
├── tests/                # tests unitaires (pytest)
├── data/raw/             # winequality-red.csv, winequality-white.csv
├── models/model.joblib
└── Dockerfile
```

## Lancer le projet

```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt

PYTHONPATH=src python -m wine_ml.train                 # ré-entraîne et sauvegarde le modèle
pytest                                                 # tests unitaires
jupyter notebook notebooks/projet_qualite_vin.ipynb    # ~13 min d'exécution complète
streamlit run app/app.py                               # application web, sur http://localhost:8501
```

### Avec Docker

```bash
docker build -t wine-ml .
docker run -p 8501:8501 wine-ml       # puis ouvrir http://localhost:8501
```

## Bonus réalisés

- [x] Solution sur GitHub
- [x] Tests unitaires (`pytest`, 10 tests)
- [x] Conteneurisation (Dockerfile, tests exécutés pendant la construction de l'image)
- [x] Application web : saisie des mesures d'un vin et prédiction avec sa probabilité

## Données

P. Cortez, A. Cerdeira, F. Almeida, T. Matos, J. Reis. *Modeling wine preferences by data mining from physicochemical properties*. Decision Support Systems, 2009. UCI Machine Learning Repository.
