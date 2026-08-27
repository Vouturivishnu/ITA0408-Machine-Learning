import pandas as pd

data = pd.DataFrame({
    "Sky": ["Sunny", "Sunny", "Rainy", "Sunny"],
    "AirTemp": ["Warm", "Warm", "Cold", "Warm"],
    "Humidity": ["Normal", "High", "High", "High"],
    "Wind": ["Strong", "Strong", "Strong", "Strong"],
    "EnjoySport": ["Yes", "Yes", "No", "Yes"]
})

attributes = list(data.columns[:-1])

S = ["Ø"] * len(attributes)
G = [["?"] * len(attributes)]

for _, row in data.iterrows():

    example = list(row.iloc[:-1])
    target = row.iloc[-1]

    if target == "Yes":

        if S[0] == "Ø":
            S = example.copy()
        else:
            for i in range(len(S)):
                if S[i] != example[i]:
                    S[i] = "?"

        G = [g for g in G if all(
            g[i] == "?" or g[i] == S[i]
            for i in range(len(S))
        )]

    else:
        new_G = []

        for g in G:
            for i in range(len(attributes)):
                if g[i] == "?":
                    if S[i] != example[i]:
                        new_g = g.copy()
                        new_g[i] = S[i]
                        new_G.append(new_g)

        if new_G:
            G = new_G

print("Specific Boundary S:")
print(S)

print("\nGeneral Boundary G:")
for g in G:
    print(g)
