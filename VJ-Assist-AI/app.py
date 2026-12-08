
"""
Smart Support Ticket Classifier API
Day 5 - Explainable Predictions, Feedback and Analysis Dashboard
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

from model.predict import predict_ticket_category


app = FastAPI(
    title="Smart Support Ticket Classifier API",
    description="Day 5 - Explainable Predictions and Feedback API",
    version="5.0"
)

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_FILE = BASE_DIR / "data" / "processed_tickets.csv"
FEEDBACK_FILE = BASE_DIR / "data" / "feedback_log.csv"
ANALYSIS_FILE = BASE_DIR / "reports" / "analysis_summary.json"


class TicketRequest(BaseModel):
    text: str


class FeedbackRequest(BaseModel):
    ticket_text: str
    predicted_label: str
    confidence: float = Field(ge=0, le=1)
    corrected_label: Optional[str] = None
    reviewer_notes: Optional[str] = None


@app.get("/")
def home():
    return {
        "message": "Smart Support Ticket Classifier API is running!",
        "version": "Day 5"
    }


@app.get("/tickets/preview")
def preview_tickets():

    if not PROCESSED_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="Processed dataset not found. Run python preprocess.py first."
        )

    try:
        df = pd.read_csv(PROCESSED_FILE)
        preview = json.loads(df.head(10).to_json(orient="records"))

        return {
            "total_preview_records": len(preview),
            "tickets": preview
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to load tickets: {str(error)}"
        )


@app.post("/predict")
def predict_ticket(request: TicketRequest):

    if not request.text.strip():
        raise HTTPException(
            status_code=400,
            detail="Ticket text cannot be empty."
        )

    try:
        result = predict_ticket_category(request.text)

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
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )


@app.post("/feedback")
def submit_feedback(feedback: FeedbackRequest):

    if not feedback.ticket_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Ticket text cannot be empty."
        )

    if not feedback.predicted_label.strip():
        raise HTTPException(
            status_code=400,
            detail="Predicted label cannot be empty."
        )

    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)

    file_exists = (
        FEEDBACK_FILE.exists()
        and FEEDBACK_FILE.stat().st_size > 0
    )

    try:
        with open(
            FEEDBACK_FILE,
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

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

        return {
            "success": True,
            "message": "Feedback saved successfully."
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to save feedback: {str(error)}"
        )


@app.get("/analysis/summary")
def get_analysis_summary():

    if not ANALYSIS_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="Analysis report not found. Run python analysis.py first."
        )

    try:
        with open(ANALYSIS_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to read analysis report: {str(error)}"
        )


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():

    if not ANALYSIS_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="Analysis report not found. Run python analysis.py first."
        )

    with open(ANALYSIS_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    class_rows = ""
    for category, score in data["class_wise_accuracy"].items():
        class_rows += (
            f"<tr><td>{html.escape(str(category))}</td>"
            f"<td>{float(score) * 100:.1f}%</td></tr>"
        )

    error_rows = ""
    for ticket in data["misclassified_tickets"]:
        error_rows += (
            "<tr>"
            f"<td>{html.escape(str(ticket['ticket_id']))}</td>"
            f"<td>{html.escape(str(ticket['actual_label']))}</td>"
            f"<td>{html.escape(str(ticket['predicted_label']))}</td>"
            f"<td>{float(ticket['confidence']) * 100:.1f}%</td>"
            "</tr>"
        )

    review_rows = ""
    for ticket in data["low_confidence_tickets"]:
        review_rows += (
            "<tr>"
            f"<td>{html.escape(str(ticket['ticket_id']))}</td>"
            f"<td>{html.escape(str(ticket['predicted_label']))}</td>"
            f"<td>{float(ticket['confidence']) * 100:.1f}%</td>"
            "</tr>"
        )

    recent_feedback = []
    if FEEDBACK_FILE.exists():
        feedback_df = pd.read_csv(FEEDBACK_FILE).tail(5).iloc[::-1]
        for _, row in feedback_df.iterrows():
            recent_feedback.append(
                "<tr>"
                f"<td>{html.escape(str(row.get('predicted_label', '')))}</td>"
                f"<td>{html.escape(str(row.get('corrected_label', '')))}</td>"
                f"<td>{html.escape(str(row.get('reviewer_notes', '')))}</td>"
                "</tr>"
            )

    feedback_rows = "".join(recent_feedback)

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>VJ Assist AI Dashboard</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
            body {{
                font-family: Arial, sans-serif;
                background: #f2f4f8;
                margin: 25px;
                color: #222;
            }}
            h1 {{ color: #17365d; }}
            .cards {{
                display: flex;
                flex-wrap: wrap;
                gap: 15px;
            }}
            .card {{
                background: white;
                padding: 20px;
                border-radius: 8px;
                min-width: 150px;
                box-shadow: 0 2px 6px #ccc;
            }}
            .number {{
                font-size: 25px;
                font-weight: bold;
                color: #1769aa;
            }}
            table {{
                width: 100%;
                border-collapse: collapse;
                background: white;
                margin-bottom: 25px;
            }}
            th, td {{
                padding: 10px;
                border: 1px solid #ddd;
                text-align: left;
            }}
            th {{ background: #17365d; color: white; }}
            h2 {{ color: #17365d; margin-top: 30px; }}
        </style>
    </head>
    <body>
        <h1>VJ Assist AI - Support Ticket Dashboard</h1>

        <div class="cards">
            <div class="card">
                Total Tickets
                <div class="number">{data['total_tickets']}</div>
            </div>
            <div class="card">
                Model Accuracy
                <div class="number">{data['overall_accuracy_percentage']}%</div>
            </div>
            <div class="card">
                Misclassified
                <div class="number">{data['misclassified_count']}</div>
            </div>
            <div class="card">
                Low Confidence
                <div class="number">{data['low_confidence_count']}</div>
            </div>
            <div class="card">
                Feedback Records
                <div class="number">{data['feedback_records']}</div>
            </div>
        </div>

        <h2>Class-wise Performance</h2>
        <table>
            <tr><th>Category</th><th>Recall</th></tr>
            {class_rows}
        </table>

        <h2>Misclassified Tickets</h2>
        <table>
            <tr>
                <th>Ticket ID</th>
                <th>Actual Category</th>
                <th>Predicted Category</th>
                <th>Confidence</th>
            </tr>
            {error_rows or '<tr><td colspan="4">No misclassified tickets</td></tr>'}
        </table>

        <h2>Low-confidence Tickets</h2>
        <table>
            <tr>
                <th>Ticket ID</th>
                <th>Predicted Category</th>
                <th>Confidence</th>
            </tr>
            {review_rows or '<tr><td colspan="3">No low-confidence tickets</td></tr>'}
        </table>

        <h2>Recent Reviewer Feedback</h2>
        <table>
            <tr>
                <th>Predicted Category</th>
                <th>Corrected Category</th>
                <th>Reviewer Notes</th>
            </tr>
            {feedback_rows or '<tr><td colspan="3">No feedback available</td></tr>'}
        </table>
    </body>
    </html>
    """


