from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import json
import pandas as pd

# Création de l'application Flask
app = Flask(__name__)
CORS(app)

# Charger le modèle
model = joblib.load("modele_random_forest_final.joblib")

# Charger les features
with open("features.json", "r") as f:
    features = json.load(f)

# Route API
@app.route("/predict", methods=["GET", "POST"])
def predict():

    if request.method == "GET":
        return jsonify({"message": "Endpoint /predict actif. Envoyez une requête POST avec vos données JSON."})

    # Recevoir les données JSON
    data = request.json

    # Recréer le DataFrame dans le bon ordre
    X = pd.DataFrame([data])[features]

    # Prediction
    prediction = model.predict(X)[0]

    # Probabilités
    probability = model.predict_proba(X).max()

    # Retour JSON
    return jsonify({
        "prediction": int(prediction),
        "probability": float(probability)
    })

# Lancer le serveur
if __name__ == "__main__":
    app.run(debug=True)