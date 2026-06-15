# app/services/prediction_service.py
# Business logic for text analysis: orchestrates ML prediction,
# polite conversion, and database persistence.

from sqlalchemy.orm import Session
from app.models.models import Conversation
from app.ml.predictor import predictor


def analyse_text(text: str, db: Session) -> Conversation:
    """
    Full pipeline for a single text input:
      1. Run ML model to detect profanity.
      2. If profanity detected, look up (or generate) the polite equivalent.
      3. Persist the result in the Conversation table.
      4. Return the saved Conversation ORM object.
    """
    # Step 1 — ML classification
    is_profanity = predictor.predict(text)

    # Step 2 — Polite conversion (only when needed)
    converted_text = None
    if is_profanity:
        converted_text = predictor.convert_to_polite(text)

    # Step 3 — Persist to database
    record = Conversation(
        original_text=text,
        converted_text=converted_text,
        is_profanity=is_profanity,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return record
