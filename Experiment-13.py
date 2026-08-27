import pandas as pd
from sklearn.linear_model import LinearRegression

data = pd.DataFrame({
    "Age": [1, 2, 3, 4, 5],
    "Mileage": [10000, 20000, 30000, 40000, 50000],
    "Price": [900000, 800000, 700000, 600000, 500000]
})

X = data[["Age", "Mileage"]]
y = data["Price"]

model = LinearRegression()

model.fit(X, y)

new_car = [[2, 18000]]

prediction = model.predict(new_car)

print("Predicted Car Price:",
      round(prediction[0], 2))
