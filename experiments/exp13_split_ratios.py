import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/student_perf.csv")
X, y = df.drop(columns="passed"), df["passed"]

ratios = [0.2, 0.3, 0.4, 0.5]
accuracies = []

for test_size in ratios:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    acc = LogisticRegression(max_iter=1000).fit(X_train, y_train).score(X_test, y_test)
    accuracies.append(acc)
    print(f"Test size {test_size:.0%} -> accuracy {acc:.3f}")

plt.plot([r * 100 for r in ratios], accuracies, marker="o")
plt.xlabel("Test size (%)")
plt.ylabel("Accuracy")
plt.title("Effect of train-test split ratio")
plt.tight_layout()
plt.savefig("outputs/exp13_split_ratio.png")
plt.close()
