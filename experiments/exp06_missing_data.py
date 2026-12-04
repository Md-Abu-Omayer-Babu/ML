import pandas as pd
from sklearn.impute import SimpleImputer

df = pd.DataFrame({
    "age": [25, None, 30, 35, None, 40],
    "salary": [30000, 45000, None, 50000, 55000, None],
    "city": ["Dhaka", "Sylhet", None, "Dhaka", "Khulna", "Sylhet"],
})
print("Original:\n", df)

print("\nDrop rows with missing values:\n", df.dropna())

filled = df.copy()
filled["age"] = filled["age"].fillna(filled["age"].mean())
filled["salary"] = filled["salary"].fillna(filled["salary"].mean())
filled["city"] = filled["city"].fillna("Unknown")
print("\nFilled (numeric mean, text 'Unknown'):\n", filled)

imputer = SimpleImputer(strategy="most_frequent")
print("\nSimpleImputer:\n", pd.DataFrame(imputer.fit_transform(df), columns=df.columns))
