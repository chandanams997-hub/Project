
import json
import pickle
from pathlib import Path
from datetime import datetime

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from evaluation import evaluate_model, save_json


BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "processed_tickets.csv"
MODEL_DIR = BASE_DIR / "artifacts"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# 1. Load processed dataset
df = pd.read_csv(DATA_FILE)

print("Dataset loaded successfully!")
print("Total tickets:", len(df))

# 2. Validate required columns
required_columns = ["model_text", "category"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

# 3. Clean training data
df = df.dropna(subset=["model_text", "category"])

df["model_text"] = df["model_text"].astype(str).str.strip()
df["category"] = df["category"].astype(str).str.strip()

df = df[
    (df["model_text"] != "") &
    (df["category"] != "")
]

if len(df) < 5:
    raise ValueError("Not enough valid tickets for training.")

X = df["model_text"]
y = df["category"]

labels = sorted(y.unique().tolist())

print("\nTicket categories:")
print(y.value_counts())

# 4. Split dataset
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

print("\nTraining tickets:", len(X_train))
print("Testing tickets:", len(X_test))

# 5. Convert text into numerical features
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2)
)

X_train_vector = vectorizer.fit_transform(X_train)
X_test_vector = vectorizer.transform(X_test)

# 6. Train classifier
model = MultinomialNB()
model.fit(X_train_vector, y_train)

# 7. Generate predictions
predictions = model.predict(X_test_vector)
probabilities = model.predict_proba(X_test_vector)

print("\nModel training completed!")

# 8. Evaluate model
metrics, confusion_data = evaluate_model(
    y_test.tolist(),
    predictions.tolist(),
    labels
)

print("\n===== MODEL EVALUATION =====")
print("Accuracy:", round(metrics["accuracy"] * 100, 2), "%")
print("Macro Precision:", round(metrics["macro_precision"], 4))
print("Macro Recall:", round(metrics["macro_recall"], 4))
print("Macro F1:", round(metrics["macro_f1"], 4))

# 9. Save confusion matrix
save_json(
    confusion_data,
    "confusion_matrix.json"
)

# 10. Save latest metrics and metadata
timestamp = datetime.now().astimezone().isoformat()

class_distribution = {
    str(key): int(value)
    for key, value in y.value_counts().items()
}

metrics_report = {
    "timestamp": timestamp,
    "model_name": "MultinomialNB",
    "dataset_size": len(df),
    "training_rows": len(X_train),
    "testing_rows": len(X_test),
    "class_distribution": class_distribution,
    "preprocessing": "TF-IDF, lowercase, English stop words, unigram and bigram",
    "threshold": 0.60,
    "metrics": metrics
}

save_json(metrics_report, "metrics_latest.json")

# 11. Save model and vectorizer
with open(MODEL_DIR / "trained_model.pkl", "wb") as file:
    pickle.dump(model, file)

with open(MODEL_DIR / "vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)

print("\nModel artifacts saved successfully!")

# 12. Append experiment tracking record
experiment_file = REPORT_DIR / "experiments.json"

if experiment_file.exists():
    with open(experiment_file, "r") as file:
        experiments = json.load(file)
else:
    experiments = []

if not isinstance(experiments, list):
    raise ValueError("experiments.json must contain a JSON list.")

run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

experiment = {
    "run_id": run_id,
    "timestamp": timestamp,
    "algorithm": "MultinomialNB",
    "dataset_size": len(df),
    "training_rows": len(X_train),
    "testing_rows": len(X_test),
    "preprocessing_summary": "TF-IDF with unigrams and bigrams",
    "threshold": 0.60,
    "metrics": metrics,
    "notes": "Day 4 evaluation experiment"
}

experiments.append(experiment)

with open(experiment_file, "w") as file:
    json.dump(experiments, file, indent=4)

print("\nExperiment saved successfully!")
print("Run ID:", run_id)
print("All Day 4 training reports generated!")
