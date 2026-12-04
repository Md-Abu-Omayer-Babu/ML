import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("data/student_perf.csv")
X, y = df.drop(columns="passed"), df["passed"]

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": make_pipeline(StandardScaler(), SVC()),
}

scores = {}
for name, model in models.items():
    acc = cross_val_score(model, X, y, cv=5).mean()
    scores[name] = acc
    print(f"{name:20s} accuracy: {acc:.3f}")

pd.Series(scores).plot(kind="bar", ylim=(0, 1))
plt.ylabel("Cross-validation accuracy")
plt.title("Model comparison")
plt.tight_layout()
plt.savefig("outputs/exp20_model_comparison.png")
plt.close()
