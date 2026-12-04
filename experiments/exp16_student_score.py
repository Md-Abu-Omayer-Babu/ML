import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/students.csv")
X, y = df.drop(columns="exam_score"), df["exam_score"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression().fit(X_train, y_train)

print("Intercept:", round(model.intercept_, 2))
print("Coefficients:", dict(zip(X.columns, model.coef_.round(2))))
print("Train R²:", round(model.score(X_train, y_train), 3))
print("Test R²:", round(model.score(X_test, y_test), 3))
print("Sample prediction:", round(model.predict(X_test.head(1))[0], 1))
