import pandas as pd
from sklearn.linear_model import LinearRegression

data = pd.DataFrame({
    "Month": [1, 2, 3, 4, 5, 6],
    "Advertising": [10, 12, 15, 18, 20, 22],
    "Sales": [100, 120, 145, 170, 190, 210]
})

X = data[["Month", "Advertising"]]
y = data["Sales"]

model = LinearRegression()

model.fit(X, y)

future = [[7, 25]]

prediction = model.predict(future)

print("Predicted Future Sales:",
      round(prediction[0], 2))
