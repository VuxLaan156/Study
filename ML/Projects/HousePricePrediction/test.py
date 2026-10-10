from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 1. Define paths
BASE_DIR = Path(__file__).resolve().parent
FILE_PATH = BASE_DIR / "datasets" / "PriceHouseTest.csv"
SAVE_DIR = BASE_DIR / "saved_models"

# 2. Load saved model and preprocessor
model = joblib.load(SAVE_DIR / "house_price_model.joblib")
preprocessor = joblib.load(SAVE_DIR / "preprocessor.joblib")

# 3. Load dataset
df = pd.read_csv(FILE_PATH)

# Remove invalid target values
df = df[df["price"] > 0].copy()

# 4. Separate features and target
X = df.drop(columns=["price"])
y = df["price"].to_numpy(dtype=float)

# 5. Apply saved preprocessing
X_processed = preprocessor.transform(X)

# 6. Make predictions
predictions = model.predict(
    X_processed.to_numpy(dtype=float)
)

# 7. Evaluate model
r2 = r2_score(y, predictions)
mae = mean_absolute_error(y, predictions)
rmse = np.sqrt(mean_squared_error(y, predictions))

print("===== MODEL EVALUATION =====")
print(f"R2 Score: {r2:.4f}")
print(f"MAE: ${mae:,.2f}")
print(f"RMSE: ${rmse:,.2f}")

# 8. Compare actual and predicted prices
results = pd.DataFrame({
    "Actual Price": y,
    "Predicted Price": predictions,
    "Absolute Error": np.abs(y - predictions)
})

print("\n===== SAMPLE PREDICTIONS =====")
print(results.head(10).to_string(index=False))
plt.figure(figsize=(9, 6))

# Actual vs predicted prices
plt.scatter(
    y,
    predictions,
    alpha=0.4,
    s=15,
    label="Predictions"
)

# Perfect prediction reference line
min_price = min(y.min(), predictions.min())
max_price = max(y.max(), predictions.max())

plt.plot(
    [min_price, max_price],
    [min_price, max_price],
    color="red",
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Price ($)")
plt.ylabel("Predicted Price ($)")
plt.title("Actual vs Predicted House Prices")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
