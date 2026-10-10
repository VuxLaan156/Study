import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
import math
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

class LogisticRegression:
    def __init__(self, learning_rate = 0.01, epochs = 10000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.m = 0.0
        self.b = 0.0
        self.x_min = None
        self.x_max = None
    def fit(self, x, y):
        n = len(x)
        self.x_min = np.min(x)
        self.x_max = np.max(x)
        x_scaled = (x - self.x_min)/(self.x_max - self.x_min)
        for i in range (self.epochs):
            z = self.m * x_scaled + self.b
            y_pred = sigmoid(z)
            dm = np.sum((y_pred - y) * x_scaled) / n
            db = np.sum(y_pred - y) / n
            self.m -= self.learning_rate * dm
            self.b -= self.learning_rate * db
    def predict(self, x):
        x_scaled = (x - self.x_min)/(self.x_max - self.x_min)
        z = self.m * x_scaled + self.b
        return (sigmoid(z) >= 0.5).astype(int)

data = pd.read_csv('C:\\Users\\Lan\\Documents\\Github\\ROAD TO AIE\\ML\\insurance_data.csv')
data_feature = 'age'
data_target = 'bought_insurance'
x = data[data_feature]
y = data[data_target]
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)
model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print('Score: ', r2_score(y_test, y_pred))


    