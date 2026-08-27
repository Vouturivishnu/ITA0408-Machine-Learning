import pandas as pd
from sklearn.ensemble import RandomForestClassifier

data = pd.DataFrame({
    "RAM": [2, 3, 4, 6, 8, 12],
    "Battery": [2500, 3000, 3500, 4000, 4500, 5000],
    "PriceRange": [0, 0, 1, 1, 2, 3]
})

X = data[["RAM", "Battery"]]
y = data["PriceRange"]

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

mobile = [[6, 4200]]

prediction = model.predict(mobile)

print("Predicted Price Range:",
      prediction[0])
