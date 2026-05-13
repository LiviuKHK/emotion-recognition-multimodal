import os
import csv
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# load dataset (ASR-generated text + emotion labels)
df = pd.read_csv("data/processed/text_dataset.csv")

X = df["text"]
y = df["emotion"]


# split dataset into train/test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# convert text → numerical features using TF-IDF
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)


# train classifier for emotion recognition from text
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)


# predictions
y_pred = model.predict(X_test_vec)


# evaluation metrics
acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, output_dict=True)

print("Accuracy:", acc)
print(classification_report(y_test, y_pred))  


# -------------------------
# SAVE MODELS
# -------------------------
os.makedirs("experiments/text_only", exist_ok=True)

joblib.dump(model, "experiments/text_only/text_model.pkl")
joblib.dump(vectorizer, "experiments/text_only/vectorizer.pkl")


# -------------------------
# SAVE EXPERIMENT RESULTS
# -------------------------
csv_path = "experiments/text_only/results.csv"
file_exists = os.path.isfile(csv_path)

with open(csv_path, "a", newline="") as f:
    writer = csv.writer(f)

    if not file_exists:
        writer.writerow(["model", "modality", "accuracy", "f1_macro"])

    writer.writerow([
        "LogReg",
        "text_TFIDF",
        acc,
        report["macro avg"]["f1-score"]
    ])

print("Saved experiment + model!")