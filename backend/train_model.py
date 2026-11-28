
import os
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Dataset paths
TRAIN_PATH = "dataset/processed/train.csv"
DEV_PATH = "dataset/processed/dev.csv"

# Load datasets
train_df = pd.read_csv(TRAIN_PATH)
dev_df = pd.read_csv(DEV_PATH)

X_train = train_df["text"].astype(str)
y_train = train_df["label"]

X_dev = dev_df["text"].astype(str)
y_dev = dev_df["label"]

print("Training records:", len(X_train))
print("Validation records:", len(X_dev))

# Create the machine learning pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            max_features=200000,
            min_df=2,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
    )
])

# Train the model
print("\nTraining model...")
model.fit(X_train, y_train)

print("Model training completed!")

# Evaluate on validation data
predictions = model.predict(X_dev)

print("\n========== VALIDATION RESULTS ==========")

print("Accuracy:", round(accuracy_score(y_dev, predictions), 4))

print("Precision:", round(
    precision_score(y_dev, predictions, zero_division=0), 4
))

print("Recall:", round(
    recall_score(y_dev, predictions, zero_division=0), 4
))

print("F1 Score:", round(
    f1_score(y_dev, predictions, zero_division=0), 4
))

print("\nClassification Report:")
print(classification_report(
    y_dev,
    predictions,
    target_names=["Credible", "Misinformation"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_dev, predictions))

# Save the trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/misinformation_model.pkl")

print("\nModel saved successfully!")
print("Location: models/misinformation_model.pkl")
