
"""
Smart Support Ticket Classifier API
Day 4 - Evaluation and Confidence-Aware Predictions
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
from pathlib import Path
import json

from model.predict import predict_ticket_category

# Initialize FastAPI application
app = FastAPI(
    title="Smart Support Ticket Classifier API",
    description="Day 4 - Evaluation and Confidence-Aware Predictions",
    version="3.0"
)

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_FILE = BASE_DIR / "data" / "processed_tickets.csv"


class TicketRequest(BaseModel):
    text: str


@app.get("/")
def home():
    return {
        "message": "Smart Support Ticket Classifier API is running!",
        "version": "Day 4"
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

        preview = json.loads(
            df.head(10).to_json(orient="records")
        )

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
