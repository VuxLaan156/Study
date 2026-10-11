
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "saved_models"


model = joblib.load(MODEL_DIR / "house_price_model.joblib")
preprocessor = joblib.load(MODEL_DIR / "preprocessor.joblib")


app = Flask(__name__)


@app.route("/")
def home():
    return jsonify({
        "message": "House Price Prediction API",
        "status": "running"
    })


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "error": "Please send a JSON object."
        }), 400

    required_fields = [
        "date", "bedrooms", "bathrooms",
        "sqft_living", "sqft_lot", "floors",
        "waterfront", "view", "condition",
        "sqft_above", "sqft_basement",
        "yr_built", "yr_renovated",
        "street", "city", "statezip", "country"
    ]

    missing = [
        field for field in required_fields
        if field not in data or data[field] is None
    ]

    if missing:
        return jsonify({
            "error": "Missing required fields",
            "fields": missing
        }), 400

    try:
        # Convert JSON to DataFrame
        df = pd.DataFrame([data])

        # Apply saved preprocessing
        X = preprocessor.transform(df)

        # Make prediction
        prediction = model.predict(
            X.to_numpy(dtype=float)
        )

        price = float(prediction[0])

        if not np.isfinite(price):
            raise ValueError("Model returned an invalid prediction.")

        return jsonify({
            "predicted_price": round(price, 2)
        })

    except (ValueError, TypeError, KeyError) as error:
        return jsonify({
            "error": str(error)
        }), 400


if __name__ == "__main__":
    app.run(debug=True)
