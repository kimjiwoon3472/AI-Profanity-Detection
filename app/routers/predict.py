# app/routers/predict.py
# POST /predict  — main ML endpoint

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.database import get_db
from app.schemas.schemas import PredictRequest, PredictResponse
from app.services.prediction_service import analyse_text

router = APIRouter(prefix="/predict", tags=["Prediction"])


@router.post(
    "",
    response_model=PredictResponse,
    summary="Analyse text for profanity",
    description=(
        "Submit a text sentence. The ML model classifies it as offensive or clean. "
        "If offensive, a polite conversion is returned. The result is stored in the database."
    ),
)
def predict(payload: PredictRequest, db: Session = Depends(get_db)):
    """
    Run profanity detection on the submitted text.

    - Uses TF-IDF + Logistic Regression to classify the sentence.
    - If profanity is detected, converts the sentence using the polite-pairs lookup.
    - Persists the result in the Conversation table.
    """
    try:
        record = analyse_text(text=payload.text, db=db)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    return PredictResponse(
        original_text=record.original_text,
        is_profanity=record.is_profanity,
        converted_text=record.converted_text,
    )
