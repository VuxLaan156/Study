import numpy as np
import tensorflow as tf
from tensorflow import keras
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
FILE_PATH = r'C:\Users\Lan\Documents\Github\ROAD TO AIE\DL\Datasets\insurance_data.csv'
df = pd.read_csv(FILE_PATH)
print(df.head())

x = df.drop(['bought_insurance'], axis = 'columns')
y = df.bought_insurance
x['age'] = x['age'] / 100

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)

print(X_train)

model = keras.Sequential([
    keras.layers.Dense(1, input_shape=(2,), activation='sigmoid', kernel_initializer='ones', bias_initializer='zeros')

])
model.compile(
    optimizer = 'adam',
    loss ='binary_crossentropy',
    metrics = ['accuracy']
)
model.fit(X_train, y_train, epochs = 5000)
model.evaluate(X_test, y_test)

def sigmoid(x):
    import math
    return 1 / (1 + math.exp(-x))
coef, intercept = model.get_weights
def prediction_function(age, affordibility):
    weighted_sum = coef[0] * age + coef[1] * affordibility + intercept
    return sigmoid(weighted_sum)

def log_loss(y_true, y_pred):
    epsilon = 1e-15
    y_pred_new = [max(i, epsilon) for i in y_pred]
    y_pred_new = [min(i, 1 - epsilon) for i in y_pred_new]
    y_pred_new = np.array(y_pred_new)
    return -np.mean(y_true * np.log(y_pred_new) + (1 - y_true) * np.log(1 - y_pred_new))
def sigmoid_numpy(X):
    return 1 / (1 + np.exp(-X))
loss_threshold = 0.4923
def gradient_descent(age, affordibility, y_true, epochs):
    w1 = w2 = 1 
    bias = 0 
    learning_rate = 0.01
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
