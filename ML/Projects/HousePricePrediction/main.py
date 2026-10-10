
from house_price import LinearRegression
from house_price.data_preprocessing import HousePricePreprocessor
from pathlib import Path
import pandas as pd
import joblib

BASE_DIR = Path(__file__).resolve().parent
FILE_PATH = BASE_DIR / "datasets" / "PriceHouse.csv"
SAVE_DIR = BASE_DIR / "saved_models"

SAVE_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(FILE_PATH)

preprocessor = HousePricePreprocessor()

X, y = preprocessor.fit_transform(df)

X = X.to_numpy(dtype=float)

model = LinearRegression()
model.fit(X, y)

joblib.dump(
    model,
    SAVE_DIR / "house_price_model.joblib"
)

joblib.dump(
    preprocessor,
    SAVE_DIR / "preprocessor.joblib"
)

print("Model and preprocessor saved successfully!")
