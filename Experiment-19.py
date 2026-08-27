import pandas as pd
from sklearn.naive_bayes import GaussianNB

data = pd.DataFrame({
    "Income": [25000, 50000, 75000, 30000,
               90000, 45000, 80000, 35000],
    "CreditScore": [550, 650, 750, 580,
                    800, 620, 780, 570],
    "LoanAmount": [200000, 300000, 400000, 250000,
                   350000, 300000, 450000, 200000],
    "LoanApproved": [0, 1, 1, 0, 1, 0, 1, 0]
})

X = data[["Income", "CreditScore", "LoanAmount"]]
y = data["LoanApproved"]

model = GaussianNB()

model.fit(X, y)

new_customer = [[60000, 700, 300000]]

prediction = model.predict(new_customer)[0]

if prediction == 1:
    print("Loan Approved")
else:
    print("Loan Not Approved")
