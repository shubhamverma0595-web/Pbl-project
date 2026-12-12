"""
Heart Disease Prediction - Flask backend
Run:  python app.py      then open  http://localhost:5000
"""

import os
import json
import joblib
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "python_src", "saved_models", "heart_model.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "python_src", "saved_models", "metrics.json")
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
PLOTS_DIR = os.path.join(BASE_DIR, "eda_plots")

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")

# columns must be in the same order as in train_models.py
FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs",
            "restecg", "thalach", "exang", "oldpeak", "slope"]

# allowed range for every input (used for validation)
RANGES = {
    "age": (1, 120), "sex": (0, 1), "cp": (1, 4), "trestbps": (60, 250),
    "chol": (50, 700), "fbs": (0, 1), "restecg": (0, 2), "thalach": (50, 250),
    "exang": (0, 1), "oldpeak": (-3, 10), "slope": (1, 3),
}

try:
    model = joblib.load(MODEL_PATH)
    print("Model loaded.")
except Exception as e:
    model = None
    print("Could not load model. Run python python_src/train_models.py first.", e)


@app.route("/")
def home():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/eda_plots/<path:filename>")
def eda_plot(filename):
    return send_from_directory(PLOTS_DIR, filename)


def get_risk_factors(v):
    """Simple rule based checks shown below the prediction (not used by the model)."""
    factors = []
    if v["age"] >= 55:
        factors.append("Age is 55 or above")
    if v["trestbps"] > 140:
        factors.append("High resting blood pressure (above 140 mm Hg)")
    if v["chol"] > 240:
        factors.append("High cholesterol (above 240 mg/dl)")
    if v["fbs"] == 1:
        factors.append("Fasting blood sugar above 120 mg/dl")
    if v["cp"] == 4:
        factors.append("Asymptomatic chest pain type")
    if v["exang"] == 1:
        factors.append("Chest pain during exercise (angina)")
    if v["oldpeak"] > 2:
        factors.append("High ST depression (above 2.0)")
    if v["thalach"] < 100:
        factors.append("Low maximum heart rate (below 100 bpm)")
    if v["slope"] in (2, 3):
        factors.append("Flat or downsloping ST slope")
    return factors


@app.route("/api/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not found. Run train_models.py first."}), 503

    data = request.get_json(silent=True) or {}
    values = {}
    for name in FEATURES:
        if name not in data or data[name] in ("", None):
            return jsonify({"error": f"Please fill the field: {name}"}), 400
        try:
            value = float(data[name])
        except ValueError:
            return jsonify({"error": f"{name} must be a number"}), 400
        low, high = RANGES[name]
        if not low <= value <= high:
            return jsonify({"error": f"{name} must be between {low} and {high}"}), 400
        values[name] = value

    row = pd.DataFrame([values], columns=FEATURES)
    probability = float(model.predict_proba(row)[0][1]) * 100

    if probability >= 70:
        level = "High"
    elif probability >= 40:
        level = "Medium"
    else:
        level = "Low"

    return jsonify({
        "prediction": int(probability >= 50),
        "probability": round(probability, 1),
        "risk_level": level,
        "risk_factors": get_risk_factors(values),
    })


@app.route("/api/metrics")
def metrics():
    try:
        with open(METRICS_PATH) as f:
            return jsonify(json.load(f))
    except FileNotFoundError:
        return jsonify({"error": "metrics.json not found"}), 404


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
