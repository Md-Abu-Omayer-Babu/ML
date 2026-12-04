import csv
import pandas as pd

rows = [
    ["Name", "Age", "City"],
    ["Alice", 22, "Dhaka"],
    ["Bob", 24, "Mymensingh"],
    ["Cara", 21, "Sylhet"],
]

# Write with the csv module
with open("data/people.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
print("Written with csv module")

# Write with Pandas
df = pd.DataFrame(rows[1:], columns=rows[0])
df.to_csv("data/people_pandas.csv", index=False)
print("\nRead back with Pandas:")
print(pd.read_csv("data/people_pandas.csv"))
