import pickle
import os
from pathlib import Path

from model.explain import get_prediction_explanation

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "artifacts"

REVIEW_THRESHOLD = float(os.getenv("REVIEW_THRESHOLD", "0.60"))

_model = None
_vectorizer = None


def load_model():
    global _model, _vectorizer

    if _model is not None and _vectorizer is not None:
        return _model, _vectorizer

    model_path = MODEL_DIR / "trained_model.pkl"
    vectorizer_path = MODEL_DIR / "vectorizer.pkl"

    if not model_path.exists() or not vectorizer_path.exists():
        raise FileNotFoundError(
            "Model artifacts not found. Run python train_model.py first."
        )

    with open(model_path, "rb") as file:
        _model = pickle.load(file)

    with open(vectorizer_path, "rb") as file:
        _vectorizer = pickle.load(file)

    return _model, _vectorizer


def predict_ticket_category(text):

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Ticket text cannot be empty.")

    model, vectorizer = load_model()

    features = vectorizer.transform([text.strip()])

    prediction = model.predict(features)[0]

    probabilities = model.predict_proba(features)[0]

    confidence = float(max(probabilities))

    scores = {
        str(label): round(float(score), 4)
        for label, score in zip(model.classes_, probabilities)
    }

    manual_review = confidence < REVIEW_THRESHOLD

    top_features = get_prediction_explanation(
        text, model, vectorizer
    )

    return {
        "predicted_label": str(prediction),
        "confidence": round(confidence, 4),
        "manual_review": manual_review,
        "review_required": manual_review,
        "review_threshold": REVIEW_THRESHOLD,
        "class_probabilities": scores,
        "top_features": top_features
    }
      
