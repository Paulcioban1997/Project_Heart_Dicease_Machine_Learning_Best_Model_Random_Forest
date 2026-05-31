# Heart Disease Prediction — Machine Learning (Random Forest)

Projet de Machine Learning comparant quatre modèles d'ensemble sur le dataset **Heart Disease UCI** pour prédire la présence d'une maladie cardiaque.

---

## Résultats — Comparaison des modèles

| Modèle | Accuracy | F1-Score | ROC-AUC |
|--------|----------|----------|---------|
| Arbre de décision | ~75% | ~74% | ~75% |
| AdaBoost | ~82% | ~82% | ~88% |
| Gradient Boosting | ~83% | ~83% | ~89% |
| **Random Forest (champion) 🏆** | **~85%** | **~85%** | **~91%** |

> Le **Random Forest** a été sélectionné comme modèle final après optimisation par GridSearchCV (validation croisée 10 plis).

---

## Structure du projet

```
Project_Heart_Disease_ML/
├── TP_comparaison_modeles.ipynb   # Notebook complet (EDA, entraînement, comparaison)
├── api.py                         # API Flask pour servir le modèle
├── requirements.txt
├── data/
│   └── heart_disease_uci.csv      # Dataset UCI Heart Disease (~303 observations)
└── model/
    ├── modele_random_forest_final.joblib   # Modèle Random Forest entraîné
    └── features.json                       # Ordre des colonnes attendu par le modèle
```

---

## Dataset

- **Source :** [UCI Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)
- **Tâche :** Classification binaire — prédire `1` (maladie cardiaque) ou `0` (sain)
- **Observations :** ~303 patients (version Cleveland)
- **Features :** 13 variables cliniques (âge, sexe, douleur thoracique, pression artérielle, cholestérol, etc.)

---

## Pipeline ML

1. **Exploration (EDA)** — distribution des variables, corrélations, valeurs manquantes
2. **Préparation** — encodage one-hot, split stratifié (80/20), `random_state=42`
3. **Entraînement** — 4 modèles : Arbre de décision, Random Forest, AdaBoost, Gradient Boosting
4. **Évaluation** — Accuracy, F1-Score, ROC-AUC, matrice de confusion, courbe ROC
5. **Optimisation** — GridSearchCV (10 plis) sur Random Forest et Gradient Boosting
6. **Sélection** — Random Forest retenu (meilleur ROC-AUC et F1-Score)
7. **Export** — `modele_random_forest_final.joblib` + `features.json`

---

## Installation

```bash
pip install -r requirements.txt
```

## Lancer l'API Flask

```bash
python api.py
```

L'API sera disponible sur `http://localhost:5000/predict` (POST avec JSON).

### Exemple de requête

```json
POST /predict
{
  "age": 55,
  "trestbps": 140,
  "chol": 250,
  "thalch": 150,
  "oldpeak": 1.5,
  "ca": 0,
  "sex_Male": 1,
  ...
}
```

### Réponse

```json
{
  "prediction": 1,
  "probability": 0.87
}
```

---

## Technologies utilisées

- Python 3.11
- scikit-learn (Random Forest, AdaBoost, Gradient Boosting, GridSearchCV)
- pandas, numpy, matplotlib, seaborn
- joblib (sauvegarde du modèle)
- Flask + flask-cors (API REST)

---

## Bonus — Application Flutter

Le dossier `heart_app/` (dans le projet original) contient une application mobile Flutter qui consomme l'API Flask pour prédire le risque cardiaque d'un patient.

---

> **Disclaimer :** Ce modèle est développé à des fins pédagogiques uniquement. Ne pas utiliser pour des décisions médicales réelles.
