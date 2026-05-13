import numpy as np
import csv
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report


# Load preprocessed dataset (MFCC features + labels)
X = np.load("data/processed/X.npy")
y = np.load("data/processed/y.npy")

print("X shape:", X.shape)
print("y shape:", y.shape)


# Split dataset into training and testing sets
# This ensures evaluation on unseen data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Train:", X_train.shape, y_train.shape)
print("Test:", X_test.shape, y_test.shape)


# Define classifier (Support Vector Machine with RBF kernel)
# Suitable for small/medium sized feature-based datasets
model = SVC(kernel="rbf", C=1.0, gamma="scale")


# Train model on MFCC features
model.fit(X_train, y_train)


# Predict emotions on test set
y_pred = model.predict(X_test)


# Evaluate performance using standard classification metrics
acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, output_dict=True)

print("\nAccuracy:", acc)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


# -------------------------
# SAVE TRAINED MODEL
# -------------------------
# Persist model for later inference (main.py)
os.makedirs("experiments/audio_only", exist_ok=True)

joblib.dump(model, "experiments/audio_only/audio_model.pkl")


# -------------------------
# SAVE EXPERIMENT RESULTS
# -------------------------
# Store evaluation metrics for comparison between models
csv_path = "experiments/audio_only/results.csv"
file_exists = os.path.isfile(csv_path)

with open(csv_path, "a", newline="") as f:
    writer = csv.writer(f)

    # write header only once
    if not file_exists:
        writer.writerow(["model", "modality", "accuracy", "f1_macro"])

    # log current experiment results
    writer.writerow([
        "SVM",
        "audio_MFCC",
        acc,
        report["macro avg"]["f1-score"]
    ])

print("Experiment saved + model saved!")