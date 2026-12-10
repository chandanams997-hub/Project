"""
VJ Assist AI - Smart Support Ticket Classifier API
Day 7 - API Release Readiness
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import csv
import json
import html
import logging

from model.predict import predict_ticket_category
from review_queue import add_review_item, get_pending_reviews

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_FILE = BASE_DIR / "data" / "processed_tickets.csv"
FEEDBACK_FILE = BASE_DIR / "data" / "feedback_log.csv"
ANALYSIS_FILE = BASE_DIR / "reports" / "analysis_summary.json"

logging.basicConfig(
    filename=BASE_DIR / "app.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

app = FastAPI(
    title="VJ Assist AI - Smart Support Ticket Classifier API",
    description="Day 7 - Release Ready Support Ticket Classification API",
    version="7.0"
)


class TicketRequest(BaseModel):
    text: str = Field(min_length=1)


class BatchTicketRequest(BaseModel):
    tickets: list[str] = Field(min_length=1, max_length=50)


class FeedbackRequest(BaseModel):
    ticket_text: str
    predicted_label: str
    confidence: float = Field(ge=0, le=1)
    corrected_label: Optional[str] = None
    reviewer_notes: Optional[str] = None


@app.get("/")
def home():
    return {
        "message": "VJ Assist AI API is running",
        "version": "7.0"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_available": (
            (BASE_DIR / "artifacts" / "trained_model.pkl").exists()
            and (BASE_DIR / "artifacts" / "vectorizer.pkl").exists()
        ),
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


@app.get("/tickets/preview")
def preview_tickets():
    if not PROCESSED_FILE.exists():
        raise HTTPException(status_code=404, detail="Processed dataset not found.")

    try:
        df = pd.read_csv(PROCESSED_FILE)
        preview = json.loads(df.head(10).to_json(orient="records"))
        return {
            "total_preview_records": len(preview),
            "tickets": preview
        }
    except Exception as error:
        logging.exception("Ticket preview failed")
        raise HTTPException(status_code=500, detail=str(error))


@app.post("/predict")
def predict_ticket(request: TicketRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Ticket text cannot be empty.")

    try:
        result = predict_ticket_category(request.text)

        if result.get("manual_review"):
            add_review_item(request.text, result)
            logging.info("Low-confidence ticket added to review queue")

        return {
            "success": True,
            "ticket_text": request.text,
            **result
        }
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        logging.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(error)}")


@app.post("/predict-batch")
def predict_batch(request: BatchTicketRequest):
    results = []

    for ticket in request.tickets:
        if not ticket.strip():
            results.append({
                "success": False,
                "error": "Ticket text cannot be empty."
            })
            continue

        try:
            prediction = predict_ticket_category(ticket)

            if prediction.get("manual_review"):
                add_review_item(ticket, prediction)

            results.append({
                "success": True,
                "ticket_text": ticket,
                **prediction
            })
        except Exception as error:
            logging.exception("Batch prediction failed")
            results.append({
                "success": False,
                "ticket_text": ticket,
                "error": str(error)
            })

    return {
        "total_tickets": len(request.tickets),
        "results": results
    }


@app.get("/review-queue")
def review_queue():
    pending = get_pending_reviews()
    return {
        "total_pending": len(pending),
        "reviews": pending
    }


@app.post("/feedback")
def submit_feedback(feedback: FeedbackRequest):
    if not feedback.ticket_text.strip():
        raise HTTPException(status_code=400, detail="Ticket text cannot be empty.")

    if not feedback.predicted_label.strip():
        raise HTTPException(status_code=400, detail="Predicted label cannot be empty.")

    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    file_exists = FEEDBACK_FILE.exists() and FEEDBACK_FILE.stat().st_size > 0

    try:
        with open(FEEDBACK_FILE, "a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "ticket_text",
                    "predicted_label",
                    "confidence",
                    "corrected_label",
                    "reviewer_notes",
                    "timestamp"
                ]
            )

            if not file_exists:
                writer.writeheader()

            writer.writerow({
                "ticket_text": feedback.ticket_text,
                "predicted_label": feedback.predicted_label,
                "confidence": feedback.confidence,
                "corrected_label": feedback.corrected_label,
                "reviewer_notes": feedback.reviewer_notes,
                "timestamp": datetime.now(timezone.utc).isoformat()
            })

        logging.info("Reviewer feedback saved")
        return {
            "success": True,
            "message": "Feedback saved successfully."
        }
    except Exception as error:
        logging.exception("Feedback saving failed")
        raise HTTPException(status_code=500, detail=str(error))


@app.get("/model-info")
def model_info():
    model_path = BASE_DIR / "artifacts" / "trained_model.pkl"
    vectorizer_path = BASE_DIR / "artifacts" / "vectorizer.pkl"

    return {
        "model_name": "Smart Support Ticket Classifier",
        "model_version": "7.0",
        "model_available": model_path.exists() and vectorizer_path.exists(),
        "model_file": model_path.name,
        "vectorizer_file": vectorizer_path.name
    }


@app.get("/analysis/summary")
def get_analysis_summary():
    if not ANALYSIS_FILE.exists():
        raise HTTPException(status_code=404, detail="Analysis report not found.")

    try:
        with open(ANALYSIS_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception as error:
        logging.exception("Analysis summary failed")
        raise HTTPException(status_code=500, detail=str(error))


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    if not ANALYSIS_FILE.exists():
        raise HTTPException(status_code=404, detail="Analysis report not found.")

    with open(ANALYSIS_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    return f"""
    <html>
    <head>
        <title>VJ Assist AI Dashboard</title>
        <style>
            body {{ font-family: Arial; margin: 30px; background: #f2f4f8; }}
            h1 {{ color: #17365d; }}
            .card {{ background: white; padding: 20px; margin: 10px 0; border-radius: 8px; }}
        </style>
    </head>
    <body>
        <h1>VJ Assist AI - Support Ticket Dashboard</h1>
        <div class="card">Total Tickets: {data.get('total_tickets', 0)}</div>
        <div class="card">Model Accuracy: {data.get('overall_accuracy_percentage', 0)}%</div>
        <div class="card">Misclassified: {data.get('misclassified_count', 0)}</div>
        <div class="card">Low Confidence: {data.get('low_confidence_count', 0)}</div>
        <div class="card">Pending Reviews: {len(get_pending_reviews())}</div>
    </body>
    </html>
    """


