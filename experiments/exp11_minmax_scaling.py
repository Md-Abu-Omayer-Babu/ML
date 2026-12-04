import pandas as pd
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("data/iris.csv")
X = df.drop(columns="target")

scaler = MinMaxScaler()
scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

print("Before scaling:\n", X.describe().loc[["min", "max"]])
print("\nAfter scaling:\n", scaled.describe().loc[["min", "max"]])
