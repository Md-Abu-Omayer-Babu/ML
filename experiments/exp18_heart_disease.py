import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/heart.csv")
X, y = df.drop(columns="disease"), df["disease"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = LogisticRegression(max_iter=1000).fit(X_train, y_train)

print(classification_report(y_test, model.predict(X_test)))

ConfusionMatrixDisplay.from_estimator(model, X_test, y_test)
plt.title("Heart disease predictions")
plt.tight_layout()
plt.savefig("outputs/exp18_heart_confusion.png")
plt.close()
