
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Load the trained model
model = joblib.load("models/misinformation_model.pkl")

# Load unseen test data
test_df = pd.read_csv("dataset/processed/test.csv")

X_test = test_df["text"].astype(str)
y_test = test_df["label"]

# Make predictions
predictions = model.predict(X_test)

print("\n========== FINAL TEST RESULTS ==========")

print("Test records:", len(test_df))

print("Accuracy:", round(
    accuracy_score(y_test, predictions), 4
))

print("Precision:", round(
    precision_score(y_test, predictions, zero_division=0), 4
))

print("Recall:", round(
    recall_score(y_test, predictions, zero_division=0), 4
))

print("Macro F1:", round(
    f1_score(y_test, predictions, average="macro", zero_division=0), 4
))

print("Weighted F1:", round(
    f1_score(y_test, predictions, average="weighted", zero_division=0), 4
))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Credible", "Misinformation"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions, labels=[0, 1]))

# Evaluate performance separately for each language
print("\n========== LANGUAGE-WISE RESULTS ==========")

test_df = test_df.copy()
test_df["prediction"] = predictions

for language, group in test_df.groupby("language"):

    language_f1 = f1_score(
        group["label"],
        group["prediction"],
        average="macro",
        zero_division=0
    )

    language_accuracy = accuracy_score(
        group["label"],
        group["prediction"]
    )

    print(
        f"{language}: "
        f"Records={len(group)}, "
        f"Accuracy={language_accuracy:.4f}, "
        f"Macro-F1={language_f1:.4f}"
    )
