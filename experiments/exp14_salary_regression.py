import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

df = pd.read_csv("data/salary.csv")
X, y = df[["experience"]], df["salary"]

model = LinearRegression().fit(X, y)
print("Intercept:", round(model.intercept_, 2))
print("Slope:", round(model.coef_[0], 2))
print("R²:", round(model.score(X, y), 3))
print("Salary at 5 years:", round(model.predict([[5]])[0], 2))

plt.scatter(X, y, label="Actual")
plt.plot(X, model.predict(X), color="red", label="Regression line")
plt.xlabel("Experience (years)")
plt.ylabel("Salary")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/exp14_salary.png")
plt.close()
