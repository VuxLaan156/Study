import numpy as np
import pandas as pd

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