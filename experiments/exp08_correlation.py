import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/house.csv")
corr = df.corr(numeric_only=True)
print("Correlation with price:\n", corr["price"].sort_values(ascending=False))

plt.figure(figsize=(6, 5))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar()
plt.xticks(range(len(corr)), corr.columns, rotation=45)
plt.yticks(range(len(corr)), corr.columns)
plt.title("Correlation matrix")
plt.tight_layout()
plt.savefig("outputs/exp08_correlation.png")
plt.close()

threshold = 0.3
selected = corr["price"].drop("price").abs()
print("\nFeatures above", threshold, "correlation:", list(selected[selected > threshold].index))
