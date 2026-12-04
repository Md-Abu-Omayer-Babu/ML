import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

df = pd.read_csv("data/house.csv")
X, y = df[["area", "bedrooms", "age"]], df["price"]

model = LinearRegression().fit(X, y)
print("Intercept:", round(model.intercept_, 2))
print("Coefficients:", dict(zip(X.columns, model.coef_.round(2))))
print("R²:", round(model.score(X, y), 3))

plt.scatter(df["area"], y, label="Actual")
plt.scatter(df["area"], model.predict(X), color="red", label="Predicted")
plt.xlabel("Area")
plt.ylabel("Price")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/exp15_house_price.png")
plt.close()
