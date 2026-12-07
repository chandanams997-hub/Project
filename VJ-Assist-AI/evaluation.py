
import json
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)


def evaluate_model(y_true, y_pred, labels):

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
    }

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    metrics["per_class_metrics"] = {
        label: report.get(label, {})
        for label in labels
    }

    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    confusion_data = {
        "labels": list(labels),
        "matrix": matrix.tolist()
    }

    return metrics, confusion_data


def save_json(data, filename):
    path = REPORT_DIR / filename

    with open(path, "w") as file:
        json.dump(data, file, indent=4)

    print("Saved:", path)
