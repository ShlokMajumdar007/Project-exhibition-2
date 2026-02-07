import json
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split

from preprocess import clean_text

# Load dataset
with open("data/english-train.json", "r", encoding="utf-8") as f:
    data = json.load(f)

texts = []
labels = []

# Simple gastro intent mapping
def map_intent(text):
    text = text.lower()
    if any(w in text for w in ["diarrhea", "loose", "stool"]):
        return "DIARRHEA"
    if any(w in text for w in ["acid", "reflux", "heartburn"]):
        return "GERD"
    if any(w in text for w in ["stomach pain", "gastritis", "burning"]):
        return "GASTRITIS"
    if any(w in text for w in ["bloating", "cramp", "ibs"]):
        return "IBS"
    if any(w in text for w in ["fever", "infection", "virus"]):
        return "INFECTION"
    return "GENERAL"

for item in data:
    patient_text = item["utterances"][0].replace("patient:", "").strip()
    intent = map_intent(patient_text)
    texts.append(clean_text(patient_text))
    labels.append(intent)

df = pd.DataFrame({"text": texts, "label": labels})

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42
)

# TF-IDF
vectorizer = TfidfVectorizer(max_features=3000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Naive Bayes
model = MultinomialNB()
model.fit(X_train_vec, y_train)

accuracy = model.score(X_test_vec, y_test)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save model
joblib.dump(vectorizer, "model/vectorizer.pkl")
joblib.dump(model, "model/classifier.pkl")

print("✅ Model trained and saved successfully")
