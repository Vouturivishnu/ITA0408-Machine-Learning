import pandas as pd
from sklearn.tree import DecisionTreeClassifier

data = pd.DataFrame({
    "Income": [25000, 50000, 75000, 30000, 90000, 45000],
    "Debt": [20000, 10000, 5000, 18000, 4000, 12000],
    "CreditScore": [550, 700, 780, 580, 820, 650],
    "Class": ["Poor", "Good", "Excellent",
              "Poor", "Excellent", "Good"]
})

X = data[["Income", "Debt", "CreditScore"]]
y = data["Class"]

model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

new_customer = [[60000, 8000, 720]]

print("Credit Score Class:",
      model.predict(new_customer)[0])
