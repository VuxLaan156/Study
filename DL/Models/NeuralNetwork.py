import numpy as np
from sklearn.model_selection import train_test_split
import pandas as pd

FILE_PATH = r'C:\Users\Lan\Documents\Github\ROAD TO AIE\DL\Datasets\insurance_data.csv'
df = pd.read_csv(FILE_PATH)
X = df.drop(['bought_insurance'], axis = 'columns')
X['age'] /= 100
y = df.bought_insurance
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.2, random_state=42)

def log_loss(y_true, y_pred):
    epsilon = 1e-15
    y_pred_new = [max(i, epsilon) for i in y_pred]
    y_pred_new = [min(i, 1 - epsilon) for i in y_pred_new]
    y_pred_new = np.array(y_pred_new)
    return -np.mean(y_true * np.log(y_pred_new) + (1 - y_true) * np.log(1 - y_pred_new))

def sigmoid_numpy(X):
    return 1 / (1 + np.exp(-X))

class NN:
    def __init__(self):
        self.w1 = 1
        self.w2 = 1
        self.bias = 0

    def fit(self, X, y, epochs, loss_threshold):
        self.w1, self.w2, self.bias = gradient_descent(X['age'], X['affordibility'], y, epochs, loss_threshold)   

    def predict(self, X):
        z = self.w1 * X['age'] + self.w2 * X['affordibility'] + self.bias
        return sigmoid_numpy(z)
def gradient_descent(age, affordibility, y_true, epochs, loss_threshold):
    w1 = w2 = 1 
    bias = 0 
    learning_rate = 0.5
    n = len(age)
    for i in range (epochs):
        weighted_sum =  w1 * age + w2 * affordibility + bias
        y_pred = sigmoid_numpy(weighted_sum)
        loss = log_loss(y_true, y_pred)
        w1d = (1 / n) * np.dot(np.transpose(age), (y_pred - y_true))
        w2d = (1 / n) * np.dot(np.transpose(affordibility), (y_pred - y_true))

        bias_d = np.mean(y_pred - y_true)
        w1 -= learning_rate * w1d
        w2 -= learning_rate * w2d
        bias -= learning_rate * bias_d

        if loss <= loss_threshold:
            break
    return w1, w2, bias 
model = NN()
model.fit(X_train, y_train, epochs=5000, loss_threshold=0.41)
y_pred = model.predict(X_test)
print(y_pred)