import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

class LinearRegression:
    def __init__(self, learning_rate = 0.01, epochs = 10000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weight = None
        self.bias = None
        self.mean = None
        self.std = None
        self.y_mean = None
        self.y_std = None
    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        n_samples, n_features = x.shape
        self.mean = x.mean(axis = 0)
        self.std = x.std(axis = 0)
        self.std[self.std == 0] = 1
        x_scale = (x - self.mean) / self.std
        self.y_mean = y.mean()
        self.y_std = y.std()
        y_scale = (y - self.y_mean) / self.y_std
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        for _ in range(self.epochs):
            y_pred = x_scale @ self.weights + self.bias
            error = y_pred - y_scale
            dw = (1/n_samples) * (x_scale.T @ error)
            db = (1/n_samples) * np.sum(error)
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
    def predict(self, x):
        x = np.asarray(x, dtype=float)
        x_scale = (x - self.mean) / self.std
        predictions = x_scale @ self.weights + self.bias
        predictions = predictions * self.y_std + self.y_mean
        return predictions
def handle_missing_values(df):
    df = df[df["price"] > 0].copy()
    for column in df.columns:
        if df[column].isnull().any():
            if pd.api.types.is_numeric_dtype(df[column]):
                mean_value = df[column].mean()
                df[column] = df[column].fillna(mean_value)
            else:
                mode_value = df[column].mode()
                if not mode_value.empty:
                    df[column] = df[column].fillna(mode_value[0])
    return df
def one_hot_encode_categorical_columns(df):
    categorical_columns = df.select_dtypes(
        include=['object', 'str', 'category', 'string']
    ).columns

    df = pd.get_dummies(
        df,
        columns=categorical_columns,
        drop_first=True
    )
    return df
def transform_features(df):
    return df.drop("date", axis=1)
def load_and_preprocess_data(file_path):
    df = pd.read_csv(file_path)
    df = transform_features(df)
    df = handle_missing_values(df)
    df = one_hot_encode_categorical_columns(df)
    return df
def main():
    file_path = r'C:\Users\Lan\Documents\Github\ROAD TO AIE\ML\Datasets\PriceHouse.csv'
    df = load_and_preprocess_data(file_path)
    X = df.drop("price", axis=1).to_numpy(dtype=float)
    y = df["price"].to_numpy(dtype=float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print(f"R²:   {r2:.4f}")
    print(f"MAE:  {mae:,.2f}")
    print(f"RMSE: {rmse:,.2f}")
if __name__ == "__main__":
    main()