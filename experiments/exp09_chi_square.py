import pandas as pd
from sklearn.feature_selection import SelectKBest, chi2

df = pd.read_csv("data/iris.csv")
X, y = df.drop(columns="target"), df["target"]

selector = SelectKBest(chi2, k=2).fit(X, y)
scores = pd.Series(selector.scores_, index=X.columns).sort_values(ascending=False)

print("Chi-square scores:\n", scores)
print("\nSelected features:", list(X.columns[selector.get_support()]))
