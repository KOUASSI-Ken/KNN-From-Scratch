import numpy as np
from KNN import *

X = np.array([
    [12.0, 28.0],
    [19.5, 31.8],
    [20.7, 32.0],
    [31.0, 39.5],
    [33.5, 49.0],
    [62.0, 52.0],
    [62.8, 5.5],
    [7.0, 63.0],
    [77.5, 50.8],
    [87.2, 60.5]
])
y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])   

split = int(0.8 * len(X))          
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

model = KNN() 

model.fit(X_train, y_train)

print("\n Prédictions ")
y_pred = model.predict(X_test)
print(f"y_true    : {y_test}")
print(f"y_predict : {np.array(y_pred)}")

print("\n Métriques")
model.metriques(X_test, y_test)
