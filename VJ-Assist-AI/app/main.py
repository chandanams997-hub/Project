
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
from pathlib import Path

# Initialize FastAPI application FIRST
app = FastAPI(
    title="VJ Assist AI API",
    description="Smart Support Ticket Classifier API",
    version="1.0.0"
)

# Root endpoint
@app.get("/")
def home():
    return {
        "message": "Welcome to VJ Assist AI API",
        "status": "Running successfully"
    }

# Load CSV dataset
DATA_PATH = Path(__file__).parent.parent / "data" / "tickets.csv"
tickets_df = pd.read_csv(DATA_PATH)
tickets_df = tickets_df.fillna("")

# Pydantic response model
class Ticket(BaseModel):
    ticket_id: str
    customer_name: str
    product: str
    issue_text: str
    priority: str
    category: str
    status: str
    created_at: str

# Health endpoint
@app.get("/health")
def health_check():
    return {
        "message": "VJ Assist AI API is running successfully",
        "total_tickets": len(tickets_df)
    }

# Get all tickets
@app.get("/tickets", response_model=list[Ticket])
def get_all_tickets():
    return tickets_df.to_dict(orient="records")

# Get one ticket by ID
@app.get("/tickets/{ticket_id}", response_model=Ticket)
def get_ticket(ticket_id: str):
    ticket = tickets_df[
        tickets_df["ticket_id"] == ticket_id
    ]

    if ticket.empty:
        raise HTTPException(
            status_code=404,
            detail="Ticket not found"
        )

    return ticket.iloc[0].to_dict()
