import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

data = pd.DataFrame({
    "Outlook": ["Sunny", "Sunny", "Overcast", "Rain",
                "Rain", "Rain", "Overcast", "Sunny"],
    "Temperature": ["Hot", "Hot", "Hot", "Mild",
                    "Cool", "Cool", "Cool", "Mild"],
    "Humidity": ["High", "High", "High", "High",
                 "Normal", "Normal", "Normal", "High"],
    "Play": ["No", "No", "Yes", "Yes",
             "Yes", "No", "Yes", "No"]
})

X = pd.get_dummies(data.drop("Play", axis=1))
y = data["Play"]

model = DecisionTreeClassifier(
    criterion="entropy",
    random_state=42
)

model.fit(X, y)

print("Decision Tree:")
print(export_text(model, feature_names=list(X.columns)))

sample = pd.DataFrame([{
    "Outlook": "Overcast",
    "Temperature": "Cool",
    "Humidity": "Normal"
}])

sample = pd.get_dummies(sample)
sample = sample.reindex(columns=X.columns, fill_value=0)

print("Prediction:", model.predict(sample)[0])
