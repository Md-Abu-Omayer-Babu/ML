import pandas as pd
import matplotlib.pyplot as plt

df = pd.DataFrame({
    "month": ["Jan", "Feb", "Mar", "Apr", "May"],
    "sales": [120, 150, 170, 160, 200],
})
print(df)
print("\nSummary:\n", df.describe())

plt.figure(figsize=(8, 3))

plt.subplot(1, 2, 1)
plt.plot(df["month"], df["sales"], marker="o")
plt.title("Sales trend")

plt.subplot(1, 2, 2)
plt.bar(df["month"], df["sales"])
plt.title("Sales by month")

plt.tight_layout()
plt.savefig("outputs/exp04_pandas_matplotlib.png")
plt.close()
print("\nPlot saved to outputs/exp04_pandas_matplotlib.png")
