import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_classif

df = pd.read_csv("data/iris.csv")
X, y = df.drop(columns="target"), df["target"]

mi = pd.Series(mutual_info_classif(X, y, random_state=42), index=X.columns)
print("Mutual information:\n", mi.sort_values(ascending=False))

mi.sort_values().plot(kind="barh")
plt.title("Mutual information with target")
plt.tight_layout()
plt.savefig("outputs/exp10_mutual_info.png")
plt.close()
