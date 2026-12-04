import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

df = pd.read_csv("data/sms.csv")
print("Class counts:\n", df["label"].value_counts())

count = CountVectorizer(stop_words="english")
X_counts = count.fit_transform(df["message"])
print("\nCount matrix shape:", X_counts.shape)
print("Some words:", list(count.get_feature_names_out()[:10]))

tfidf = TfidfVectorizer(stop_words="english")
X_tfidf = tfidf.fit_transform(df["message"])
print("\nTF-IDF matrix shape:", X_tfidf.shape)
print("First 3 rows, first 6 features:\n",
      pd.DataFrame(X_tfidf[:3].toarray(), columns=tfidf.get_feature_names_out()).iloc[:, :6])
