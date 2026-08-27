import numpy as np
from sklearn.neural_network import MLPClassifier

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([0, 1, 1, 0])

model = MLPClassifier(
    hidden_layer_sizes=(4,),
    activation="relu",
    solver="lbfgs",
    max_iter=2000,
    random_state=42
)

model.fit(X, y)

pred = model.predict(X)

print("Actual:", y)
print("Predicted:", pred)
print("Accuracy:", model.score(X, y))
