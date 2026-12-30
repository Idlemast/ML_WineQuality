# Rapport technique : classification de la qualité du vin

Machine Learning I, Efrei Paris, 2026-2027. Projet 2.

## 1. Problème

Il s'agit de prédire si un vin est bon (note de dégustation ≥ 7 sur 10) à partir de 11 mesures physico-chimiques et de sa couleur. Les données UCI *Wine Quality* comptent 1599 rouges et 4898 blancs. Les deux fichiers sont utilisés, ce qui introduit une variable catégorielle, `type`.

## 2. Prétraitement

| Point | Constat | Décision |
|---|---|---|
| Valeurs manquantes | aucune | rien à faire |
| Doublons exacts | 1177 (18 %) ; avec eux, 30 % du test a une copie en apprentissage et l'AUC CV passe de 0,86 à 0,93 | **suppression** avant découpage, il reste 5320 vins |
| Valeurs aberrantes | 21 % des vins ont au moins une valeur hors 1,5 × IQR, surtout des rouges (48 % des rouges contre 11 % des blancs) | **écrêtage** aux quantiles 1-99 % appris sur l'apprentissage (supprimer ferait perdre des vins réels, surtout des rouges) |
| Variable catégorielle | `type` : rouge / blanc | one-hot à une colonne `is_red` (évite la colinéarité parfaite) |
| Cible | qualité ≥ 7 | 19 % de bons vins, donc **déséquilibre** |
| Échelles | de 0,99 (densité) à 440 (SO₂ total) | standardisation dans chaque pipeline |
| Découpage | sans objet | stratifié 80/20 (4256 / 1064), test utilisé une seule fois |

L'écrêtage améliore à peine l'AUC (+0,001 à +0,003). Il est conservé parce qu'il ne supprime aucune donnée et qu'il protège l'application contre des saisies extrêmes.

## 3. Analyse exploratoire

- L'**alcool** est la variable la plus liée à la qualité (r = +0,42). La **densité** suit (−0,30), mais elle reflète en grande partie l'alcool (r = −0,66) et le sucre (r = +0,52). Les **chlorures** (−0,16) et l'**acidité volatile** (−0,14) pénalisent la note.
- Les paires redondantes sont SO₂ libre et SO₂ total (0,72), densité et alcool (0,66), type et SO₂ total (0,69).
- Rouges et blancs sont chimiquement très différents. Les rouges atteignent moins souvent la note 7 (13,5 % contre 21 %).

![Corrélations](figures/correlation_matrix.png)

## 4. Sélection de variables

Sept méthodes ont été comparées :

- **filtres** : Pearson, ANOVA F, χ², information mutuelle ;
- **wrapper** : RFE avec régression logistique ;
- **embarquées** : régression logistique L1, importance Random Forest.

Le vote donne l'ordre : alcool (7/7), acidité volatile (7/7), densité (6), chlorures (5), sucre résiduel (4), type, SO₂ total, sulfates, acide citrique, pH, acidité fixe, SO₂ libre (0).

On ajoute ensuite les variables une à une dans cet ordre. **L'AUC est la meilleure avec les 12 variables** : entre 6 et 12 variables, elle passe de 0,821 à 0,849 pour la Random Forest et de 0,815 à 0,844 pour le SVM. La hausse n'est pas régulière : la Random Forest recule de 0,794 à 0,755 à l'ajout de la deuxième variable. Les filtres univariés ignorent des interactions que les modèles non linéaires exploitent. Toutes les variables sont donc gardées, et la sélection sert à l'interprétation.

![AUC selon k](figures/auc_vs_k.png)

## 5. Modèles

| Modèle | Nature | Justification |
|---|---|---|
| Régression logistique | linéaire | référence interprétable, faible variance |
| k-NN | non linéaire, distance | sans hypothèse de forme ; exige la standardisation |
| Arbre de décision | non linéaire, seuils | lisible, insensible aux échelles ; variance élevée |
| Naive Bayes gaussien | probabiliste | rapide, mais hypothèses d'indépendance et de normalité fausses ici |
| SVM RBF | non linéaire, marge | robuste au bruit |
| Random Forest | bagging | réduit la variance des arbres |
| AdaBoost | boosting | réduit le biais |
| Stacking kNN + SVM + NB puis LR | méta-modèle | exemple du cours |

Chaque modèle est un pipeline qui enchaîne écrêtage, standardisation et classifieur, avec `class_weight="balanced"` quand le modèle le permet.

**Validation croisée à 5 plis, modèles par défaut, seuil 0,5 :**

| Modèle | AUC train | AUC CV | F1 CV | Rappel CV |
|---|---|---|---|---|
| Random Forest | 1,000 | **0,849** | 0,444 | 0,33 |
| SVM RBF | 0,881 | 0,844 | **0,547** | 0,81 |
| Régression logistique | 0,836 | 0,832 | 0,533 | 0,78 |
| Stacking | 0,872 | 0,832 | 0,536 | 0,70 |
| AdaBoost | 0,857 | 0,827 | 0,422 | 0,33 |
| k-NN | 0,873 | 0,820 | 0,427 | 0,34 |
| Naive Bayes | 0,781 | 0,777 | 0,495 | 0,64 |
| Arbre de décision | 1,000 | 0,647 | 0,429 | 0,42 |

Au seuil 0,5, le F1 dépend surtout du calibrage des probabilités. Les modèles pondérés ont un rappel élevé, alors que la Random Forest, le k-NN et AdaBoost sont trop prudents sur la classe rare. L'AUC sert donc de critère d'optimisation, et le seuil est réglé à part.

## 6. Biais / variance

- La **régression logistique** et **Naive Bayes** ont un écart train-CV de 0,004 et une courbe d'apprentissage plate : leur limite est un **biais élevé**.
- L'**arbre non contraint** passe de 1,0 en apprentissage à 0,65 en CV : **variance très élevée**. La courbe de validation situe l'optimum à une profondeur de 4.
- La **Random Forest** a une AUC train de 1,0 mais la meilleure AUC CV. L'agrégation de 400 arbres réduit la variance, et sa courbe de validation continue de monter avec la taille d'apprentissage.

![Courbes d'apprentissage](figures/learning_curves.png)

## 7. Optimisation

| Modèle | Méthode | Meilleurs paramètres | AUC CV avant et après |
|---|---|---|---|
| Arbre | Grid (80) | profondeur 4, entropie, feuille ≥ 20 | de 0,647 à **0,801** |
| k-NN | Grid (28) | k = 41, distance de Manhattan, pondération par la distance | de 0,820 à 0,840 |
| Random Forest | Random (40) | 720 arbres, max_depth 24, √p | de 0,849 à 0,851 |
| AdaBoost | Random (40) | 539 estimateurs, taux d'apprentissage 0,60 | de 0,827 à 0,830 |
| Naive Bayes | Grid (12) | var_smoothing = 0,1 | de 0,777 à 0,779 |
| Régression logistique | Grid (12) | C = 0,1, L2 | de 0,832 à 0,832 |
| SVM RBF | Random (40) | C = 145, γ = 0,007 | de 0,844 à 0,843 |

Les gains viennent de la réduction de variance (arbre, k-NN). La régression logistique est limitée par son biais, pas par ses hyperparamètres.

**Seuil de décision.** Il est choisi pour maximiser le F1 sur les probabilités hors-échantillon de l'apprentissage. Pour la Random Forest, il vaut 0,30 et fait passer le F1 CV de 0,448 à 0,562.

## 8. Résultats sur le test

| Modèle | Seuil | Accuracy | Précision | Rappel | F1 | AUC |
|---|---|---|---|---|---|---|
| **Random Forest** | 0,30 | **0,832** | **0,545** | 0,693 | **0,610** | **0,880** |
| SVM RBF | 0,31 | 0,809 | 0,498 | 0,703 | 0,583 | 0,849 |
| k-NN | 0,31 | 0,811 | 0,502 | 0,658 | 0,570 | 0,859 |
| Stacking | 0,55 | 0,793 | 0,469 | 0,663 | 0,549 | 0,846 |
| AdaBoost | 0,45 | 0,764 | 0,429 | 0,733 | 0,541 | 0,824 |
| Régression logistique | 0,59 | 0,770 | 0,431 | 0,663 | 0,522 | 0,819 |
| Arbre de décision | 0,58 | 0,719 | 0,379 | 0,752 | 0,504 | 0,794 |
| Naive Bayes | 0,42 | 0,726 | 0,372 | 0,649 | 0,473 | 0,766 |

Le classement en test selon l'AUC est proche de celui de la validation croisée, avec des écarts d'AUC ≤ 0,04 : le protocole était fiable. Deux paires de modèles voisins s'inversent : le k-NN passe devant le SVM, et AdaBoost devant la régression logistique. La matrice de confusion de la Random Forest donne 140 vrais positifs, 62 faux négatifs, 117 faux positifs et 745 vrais négatifs.

![ROC / PR](figures/roc_pr_curves.png)

## 9. Interprétation

- **Importance par permutation (test).** Mélanger l'alcool fait perdre 0,13 d'AUC, l'acidité volatile 0,035 et les chlorures 0,028. La couleur n'apporte rien une fois la chimie connue.
- **Coefficients de la régression logistique.** Le sucre résiduel y a un coefficient positif, alors que sa corrélation simple avec la cible est négative. C'est l'effet de la colinéarité densité / sucre / alcool : un coefficient se lit « à autres variables fixées ».

## 10. Limites

- La note vient de dégustateurs, donc l'étiquetage est bruité, ce qui plafonne la performance. Un F1 de 0,61 sur une classe à 19 % (contre 0,32 en prédisant « bon » pour tous les vins) est un résultat solide.
- Les données ne couvrent qu'une seule appellation.
- Pistes : régression ou classification ordinale sur la note complète, variables construites (SO₂ lié, rapport SO₂ libre/total), gradient boosting.
