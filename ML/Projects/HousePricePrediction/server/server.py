
from pathlib import Path
from datetime import date
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "saved_models"

print("Model directory:", MODEL_DIR)
print("Model exists:", (MODEL_DIR / "house_price_model.joblib").exists())

model = joblib.load(MODEL_DIR / "house_price_model.joblib")
preprocessor = joblib.load(MODEL_DIR / "preprocessor.joblib")


app = Flask(
    __name__,
    template_folder="../client",
    static_folder="../client",
    static_url_path="/static"
)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "error": "Please send a JSON object."
        }), 400
    data.setdefault("yr_renovated", 0)
    data.setdefault("date", date.today().isoformat())
    required_fields = [
        "bedrooms", "bathrooms",
        "sqft_living", "sqft_lot", "floors",
        "condition",
        "yr_built", "yr_renovated",
        "city",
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
        df = pd.DataFrame([data])

        X = preprocessor.transform(df)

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
