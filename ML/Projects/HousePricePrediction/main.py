from house_price import LinearRegression, HousePricePreprocessor
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


BASE_DIR = Path(__file__).resolve().parent
FILE_PATH = BASE_DIR / "datasets" / "PriceHouse.csv"
SAVE_DIR = BASE_DIR / "saved_models"

SAVE_DIR.mkdir(parents=True, exist_ok=True)


df = pd.read_csv(FILE_PATH)


df = df[df["price"] > 0].copy()


train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)


preprocessor = HousePricePreprocessor()

X_train, y_train = preprocessor.fit_transform(train_df)


X_test = preprocessor.transform(test_df)
y_test = test_df["price"].to_numpy(dtype=float)

model = LinearRegression()
model.fit(X_train.to_numpy(dtype=float), y_train)


y_pred = model.predict(X_test.to_numpy(dtype=float))

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"R² Score: {r2:.4f}")
print(f"MAE: {mae:,.2f}")
print(f"RMSE: {rmse:,.2f}")

# 6. Save trained model and preprocessor
joblib.dump(model, SAVE_DIR / "house_price_model.joblib")
joblib.dump(preprocessor, SAVE_DIR / "preprocessor.joblib")

print("Model and preprocessor saved successfully!")