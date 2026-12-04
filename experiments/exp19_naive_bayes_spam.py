import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

df = pd.read_csv("data/sms.csv")
X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["label"], test_size=0.3, random_state=42, stratify=df["label"]
)

model = Pipeline([
    ("vectorizer", CountVectorizer()),
    ("nb", MultinomialNB()),
])
model.fit(X_train, y_train)

print("Accuracy:", round(accuracy_score(y_test, model.predict(X_test)), 3))
for msg in ["win a free prize now", "let's meet for lunch"]:
    print(f"{msg!r} -> {model.predict([msg])[0]}")
