
import json
import pickle
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "processed_tickets.csv"
MODEL_FILE = BASE_DIR / "artifacts" / "trained_model.pkl"
VECTORIZER_FILE = BASE_DIR / "artifacts" / "vectorizer.pkl"
FEEDBACK_FILE = BASE_DIR / "data" / "feedback_log.csv"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

REVIEW_THRESHOLD = 0.60


def generate_analysis():

    # 1. Load dataset
    df = pd.read_csv(DATA_FILE)

    df = df.dropna(subset=["model_text", "category"])
    df["model_text"] = df["model_text"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()

    df = df[
        (df["model_text"] != "") &
        (df["category"] != "")
    ]

    X = df["model_text"]
    y = df["category"]

    labels = sorted(y.unique().tolist())

    # 2. Recreate the same test split used during training
    test_count = max(1, int(len(df) * 0.2))

    can_stratify = (
        y.value_counts().min() >= 2
        and test_count >= y.nunique()
        and len(df) - test_count >= y.nunique()
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y if can_stratify else None
    )

    # 3. Load trained model and vectorizer
    with open(MODEL_FILE, "rb") as file:
        model = pickle.load(file)

    with open(VECTORIZER_FILE, "rb") as file:
        vectorizer = pickle.load(file)

    # 4. Predict test tickets
    test_features = vectorizer.transform(X_test)

    predictions = model.predict(test_features)
    probabilities = model.predict_proba(test_features)

    confidences = probabilities.max(axis=1)

    # 5. Calculate overall accuracy
    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    # 6. Calculate class-wise accuracy
    class_accuracy = {}

    for label in labels:
        class_accuracy[label] = round(
            report.get(label, {}).get("recall", 0.0),
            4
        )

    # 7. Find incorrect predictions
    misclassified = []

    for index, (actual, predicted) in enumerate(
        zip(y_test.tolist(), predictions)
    ):
        if actual != predicted:
            misclassified.append({
                "ticket_id": str(
                    df.loc[X_test.index[index], "ticket_id"]
                ) if "ticket_id" in df.columns else "Unknown",
                "ticket_text": X_test.iloc[index],
                "actual_label": str(actual),
                "predicted_label": str(predicted),
                "confidence": round(float(confidences[index]), 4)
            })

    # 8. Find low-confidence predictions
    low_confidence = []

    for index, confidence in enumerate(confidences):
        if confidence < REVIEW_THRESHOLD:
            low_confidence.append({
                "ticket_id": str(
                    df.loc[X_test.index[index], "ticket_id"]
                ) if "ticket_id" in df.columns else "Unknown",
                "ticket_text": X_test.iloc[index],
                "predicted_label": str(predictions[index]),
                "confidence": round(float(confidence), 4),
                "review_required": True
            })

    # 9. Count feedback records
    feedback_count = 0

    if FEEDBACK_FILE.exists():
        feedback_df = pd.read_csv(FEEDBACK_FILE)
        feedback_count = len(feedback_df)

    # 10. Prepare analysis summary
    summary = {
        "total_tickets": int(len(df)),
        "training_tickets": int(len(X_train)),
        "testing_tickets": int(len(X_test)),
        "overall_accuracy": round(float(accuracy), 4),
        "overall_accuracy_percentage": round(float(accuracy) * 100, 2),
        "class_wise_accuracy": class_accuracy,
        "misclassified_count": len(misclassified),
        "misclassified_tickets": misclassified,
        "low_confidence_count": len(low_confidence),
        "review_threshold": REVIEW_THRESHOLD,
        "low_confidence_tickets": low_confidence,
        "feedback_records": feedback_count
    }

    # 11. Save JSON report
    output_file = REPORT_DIR / "analysis_summary.json"

    with open(output_file, "w") as file:
        json.dump(summary, file, indent=4)

    print("\n===== DAY 5 ANALYSIS SUMMARY =====")
    print("Total tickets:", len(df))
    print("Training tickets:", len(X_train))
    print("Testing tickets:", len(X_test))
    print("Overall accuracy:", round(accuracy * 100, 2), "%")
    print("Class-wise accuracy:", class_accuracy)
    print("Misclassified tickets:", len(misclassified))
    print("Low-confidence tickets:", len(low_confidence))
    print("Feedback records:", feedback_count)
    print("\nAnalysis report saved:", output_file)


if __name__ == "__main__":
    generate_analysis()
