
import pandas as pd
import re
from pathlib import Path

# Project data folder
BASE_DIR = Path(__file__).resolve().parent
RAW_FILE = BASE_DIR / "data" / "raw_tickets.csv"
PROCESSED_FILE = BASE_DIR / "data" / "processed_tickets.csv"

# Required columns
REQUIRED_COLUMNS = [
    "ticket_id",
    "subject",
    "description",
    "priority",
    "channel",
    "category"
]

# Urgent keywords
URGENT_WORDS = [
    "urgent", "asap", "down",
    "error", "failed", "issue"
]


# Step 1: Load and validate dataset
def load_dataset():

    df = pd.read_csv(RAW_FILE)

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("Dataset loaded successfully!")
    return df


# Step 2: Clean text
def clean_text(text):

    if pd.isna(text):
        return ""

    text = str(text).lower().strip()

    # Remove special characters
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Step 3: Preprocess tickets
def preprocess_data(df):

    before_count = len(df)

    # Remove rows with both subject and description empty
    df = df.dropna(
        subset=["subject", "description"],
        how="all"
    ).copy()

    # Clean subject and description
    df["subject"] = df["subject"].apply(clean_text)
    df["description"] = df["description"].apply(clean_text)

    # Remove rows that become empty after cleaning
    df = df[
        (df["subject"] != "") |
        (df["description"] != "")
    ].copy()

    # Handle missing or invalid values
    valid_priorities = ["low", "medium", "high", "critical"]
    valid_channels = ["email", "portal", "chat"]
    valid_categories = [
        "account", "technical", "payment",
        "network", "hardware", "software", "general"
    ]

    df["priority"] = (
        df["priority"].fillna("medium")
        .astype(str).str.lower().str.strip()
    )
    df.loc[
        ~df["priority"].isin(valid_priorities),
        "priority"
    ] = "medium"

    df["channel"] = (
        df["channel"].fillna("portal")
        .astype(str).str.lower().str.strip()
    )
    df.loc[
        ~df["channel"].isin(valid_channels),
        "channel"
    ] = "portal"

    df["category"] = (
        df["category"].fillna("general")
        .astype(str).str.lower().str.strip()
    )
    df.loc[
        ~df["category"].isin(valid_categories),
        "category"
    ] = "general"

    # Step 4: Combine subject and description
    df["model_text"] = (
        df["subject"] + " " + df["description"]
    ).str.strip()

    # Step 5: Generate derived features
    df["text_length"] = df["model_text"].str.len()

    df["word_count"] = (
        df["model_text"].str.split().str.len()
    )

    df["has_urgent_words"] = df["model_text"].apply(
        lambda text: any(
            word in text.split()
            for word in URGENT_WORDS
        )
    )

    # Step 6: Save processed dataset
    df.to_csv(PROCESSED_FILE, index=False)

    after_count = len(df)

    print("\nPreprocessing completed!")
    print("Rows before cleaning:", before_count)
    print("Rows after cleaning:", after_count)
    print("Rows removed:", before_count - after_count)
    print("Processed file:", PROCESSED_FILE)

    return df


# Step 7: Run complete pipeline
if __name__ == "__main__":

    raw_data = load_dataset()

    processed_data = preprocess_data(raw_data)

    print("\nProcessed Dataset Preview:")
    print(processed_data.head(5).to_string(index=False))
