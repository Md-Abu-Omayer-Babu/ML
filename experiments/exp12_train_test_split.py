import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/iris.csv")
X, y = df.drop(columns="target"), df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Total samples:", X.shape[0])
print("Train:", X_train.shape[0], "| Test:", X_test.shape[0])
print("\nTrain class counts:\n", y_train.value_counts())
print("\nTest class counts:\n", y_test.value_counts())
