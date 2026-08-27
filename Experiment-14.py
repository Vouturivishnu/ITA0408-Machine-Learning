import pandas as pd
from sklearn.linear_model import LinearRegression

data = pd.DataFrame({
    "Area": [1000, 1200, 1500, 1800, 2000],
    "Bedrooms": [2, 2, 3, 3, 4],
    "Price": [2000000, 2400000, 3000000,
              3600000, 4000000]
})

X = data[["Area", "Bedrooms"]]
y = data["Price"]

model = LinearRegression()

model.fit(X, y)

new_house = [[1600, 3]]

prediction = model.predict(new_house)

print("Predicted House Price:",
      prediction[0])
