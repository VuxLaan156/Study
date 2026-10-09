import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

class LinearRegression:
    def __init__(self, learning_rate=0.01, n_iterations=10000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.m = 0.0
        self.b = 0.0 
        self.x_min = None
        self.x_max = None
    def fit(self, x, y):
        n = len(x)
        self.x_min = np.min(x)
        self.x_max = np.max(x)
        x_scaled = (x - self.x_min)/(self.x_max - self.x_min)
        for i in range(self.n_iterations):
            y_pred = self.m * x_scaled + self.b
            dm = (-2 / n) * np.sum((y - y_pred) * x_scaled)
            db = (-2 / n) * np.sum(y - y_pred)
            self.m -= self.learning_rate * dm
            self.b -= self.learning_rate * db
    def predict(self, x):
        x_scaled = (x - self.x_min)/(self.x_max - self.x_min)
        return self.m * x_scaled + self.b
def main(): 
    data = pd.read_csv('C:\\Users\\Lan\\Documents\\Github\\ROAD TO AIE\\canada_per_capita_income.csv')

    data_features = 'year'
    data_target = 'per capita income (US$)'
    data = data[[data_features] + [data_target]].dropna(axis='rows')
    y = data[data_target]
    x = data[data_features]
    X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
 )
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_predict = model.predict(X_test)
    print("Score: ", r2_score(y_test, y_predict))
if __name__ == "__main__":
    main()