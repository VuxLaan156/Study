from house_price import LinearRegression, load_and_preprocess_data
from pathlib import Path
import pandas as pd
import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
FILE_PATH = BASE_DIR / 'datasets' / 'PriceHouse.csv'
SAVE_DIR = BASE_DIR / 'save_models'
SAVE_DIR.mkdir(parents=True, exist_ok=True)
df = load_and_preprocess_data(FILE_PATH)
X = df.drop(["price"], axis = 'columns')
feature_columns = X.columns.tolist()
X = X.to_numpy(dtype=float)
y = df["price"].to_numpy(dtype=float)
model = LinearRegression()
model.fit(X, y)
joblib.dump(feature_columns, SAVE_DIR / 'feature_columns.joblib')
joblib.dump(model, SAVE_DIR / 'house_price_model.joblib')
print('Model saved successfully!')
