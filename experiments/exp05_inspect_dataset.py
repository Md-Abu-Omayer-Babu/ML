import pandas as pd

df = pd.read_csv("data/iris.csv")

print("First 5 rows:\n", df.head())
print("\nShape:", df.shape)
print("\nColumns:", list(df.columns))
print("\nData types:\n", df.dtypes)
print("\nSummary:\n", df.describe())
print("\nMissing values per column:\n", df.isnull().sum())
