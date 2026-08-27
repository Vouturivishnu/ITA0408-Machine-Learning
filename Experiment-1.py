import pandas as pd
data = pd.DataFrame({
    "Sky": ["Sunny", "Sunny", "Rainy", "Sunny"],
    "AirTemp": ["Warm", "Warm", "Cold", "Warm"],
    "Humidity": ["Normal", "High", "High", "High"],
    "Wind": ["Strong", "Strong", "Strong", "Strong"],
    "PlayTennis": ["Yes", "Yes", "No", "Yes"]
})
hypothesis = ["0"] * (len(data.columns) - 1)

for _, row in data.iterrows():
    if row["PlayTennis"] == "Yes":
        if hypothesis == ["0"] * 4:
            hypothesis = list(row.iloc[:-1])
        else:
            for i in range(len(hypothesis)):
                if hypothesis[i] != row.iloc[i]:
                    hypothesis[i] = "?"
print("Most Specific Hypothesis:")
print(hypothesis)
