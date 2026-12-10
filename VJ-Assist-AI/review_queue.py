import json
import uuid
from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent
QUEUE_FILE = BASE_DIR / "data" / "review_queue.json"


def load_review_queue():
    if not QUEUE_FILE.exists():
        return []

    with open(QUEUE_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def add_review_item(ticket_text, prediction):
    QUEUE_FILE.parent.mkdir(parents=True, exist_ok=True)
    queue = load_review_queue()

    item = {
        "review_id": str(uuid.uuid4()),
        "ticket_text": ticket_text,
        "predicted_label": prediction["predicted_label"],
        "confidence": prediction["confidence"],
        "status": "pending",
        "created_at": datetime.now(timezone.utc).isoformat()
    }

    queue.append(item)

    with open(QUEUE_FILE, "w", encoding="utf-8") as file:
        json.dump(queue, file, indent=4)

    return item


def get_pending_reviews():
    return [
        item for item in load_review_queue()
        if item.get("status") == "pending"
    ]
