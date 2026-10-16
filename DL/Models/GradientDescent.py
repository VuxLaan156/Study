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
y_pred = model.predict(X_test)
print(y_pred)
