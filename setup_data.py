"""Generate all demo datasets used by the experiments (run once)."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.datasets import load_iris

rng = np.random.default_rng(42)
DATA = Path(__file__).parent / "data"
DATA.mkdir(exist_ok=True)
(Path(__file__).parent / "outputs").mkdir(exist_ok=True)

# 14. Salary vs experience
experience = np.arange(1, 16)
salary = 25000 + 6000 * experience + rng.normal(0, 4000, len(experience))
pd.DataFrame({"experience": experience, "salary": salary.round(0)}).to_csv(DATA / "salary.csv", index=False)

# 15. House price
area = rng.integers(800, 3500, 60)
bedrooms = rng.integers(1, 6, 60)
age = rng.integers(0, 40, 60)
price = 1500 * area + 20000 * bedrooms - 3000 * age + rng.normal(0, 150000, 60)
pd.DataFrame({"area": area, "bedrooms": bedrooms, "age": age, "price": price.round(0)}).to_csv(DATA / "house.csv", index=False)

# 16. Student exam score (multiple regression)
hours = rng.uniform(0, 10, 80).round(1)
attendance = rng.uniform(50, 100, 80).round(1)
previous = rng.uniform(40, 100, 80).round(1)
score = 10 + 5 * hours + 0.4 * attendance + 0.35 * previous + rng.normal(0, 5, 80)
pd.DataFrame({"hours": hours, "attendance": attendance, "previous_score": previous, "exam_score": score.round(1)}).to_csv(DATA / "students.csv", index=False)

# 17. Pass/fail
hours = rng.uniform(0, 10, 100).round(1)
attendance = rng.uniform(40, 100, 100).round(1)
logit = 0.9 * hours + 0.08 * attendance - 10
passed = (rng.random(100) < 1 / (1 + np.exp(-logit))).astype(int)
pd.DataFrame({"hours": hours, "attendance": attendance, "passed": passed}).to_csv(DATA / "passfail.csv", index=False)

# 18. Heart disease
age = rng.integers(30, 75, 200)
chol = rng.integers(150, 350, 200)
max_hr = rng.integers(90, 200, 200)
logit = 0.06 * age + 0.012 * chol - 0.03 * max_hr - 6
disease = (rng.random(200) < 1 / (1 + np.exp(-logit))).astype(int)
pd.DataFrame({"age": age, "cholesterol": chol, "max_hr": max_hr, "disease": disease}).to_csv(DATA / "heart.csv", index=False)

# 07 & 19. SMS spam
ham = [
    "hey, are we meeting for lunch today?",
    "please send me the notes from class",
    "I will call you when I reach home",
    "can you pick up some milk on the way?",
    "the exam is moved to next Monday",
    "let's study together this evening",
    "happy birthday! have a great day",
    "see you at the library at 5",
    "mom asked you to call her back",
    "the project report is due tomorrow",
    "good morning, did you sleep well?",
    "I finished the assignment last night",
    "do you want to watch a movie tonight?",
    "thanks for your help yesterday",
    "the bus is running late again",
]
spam = [
    "WIN a free iPhone now! click the link",
    "congratulations! you won a cash prize",
    "claim your free gift card today",
    "urgent! your account will be blocked",
    "buy cheap medicines online no prescription",
    "you have won 10000 dollars, call now",
    "limited offer! 50% off everything",
    "click here to get your free ringtone",
    "earn money fast from home",
    "your loan is approved, apply now",
    "free entry in a weekly competition",
    "act now! this offer expires today",
    "get rich quickly with this secret",
    "verify your bank details immediately",
    "text WIN to 80086 to receive your prize",
]
labels = ["ham"] * len(ham) + ["spam"] * len(spam)
pd.DataFrame({"label": labels, "message": ham + spam}).to_csv(DATA / "sms.csv", index=False)

# 20. Student performance pipeline
hours = rng.uniform(0, 10, 200).round(1)
attendance = rng.uniform(40, 100, 200).round(1)
previous = rng.uniform(40, 100, 200).round(1)
sleep = rng.uniform(4, 10, 200).round(1)
logit = 0.8 * hours + 0.07 * attendance + 0.05 * previous + 0.1 * sleep - 12
passed = (rng.random(200) < 1 / (1 + np.exp(-logit))).astype(int)
pd.DataFrame({"hours": hours, "attendance": attendance, "previous_score": previous, "sleep": sleep, "passed": passed}).to_csv(DATA / "student_perf.csv", index=False)

# Iris (bundled with scikit-learn, saved as CSV)
load_iris(as_frame=True).frame.to_csv(DATA / "iris.csv", index=False)

print(f"Datasets written to {DATA}")
