# app/routers/profanity_words.py
# GET /profanity-words and POST /profanity-words

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List
from app.database import get_db
from app.schemas.schemas import ProfanityWordCreate, ProfanityWordResponse
from app.services.profanity_word_service import get_all_words, create_word

router = APIRouter(prefix="/profanity-words", tags=["Profanity Dictionary"])


@router.get(
    "",
    response_model=List[ProfanityWordResponse],
    summary="List all profanity words in the dictionary",
)
def list_words(db: Session = Depends(get_db)):
    """Return all stored profanity words, sorted alphabetically."""
    return get_all_words(db)


@router.post(
    "",
    response_model=ProfanityWordResponse,
    status_code=201,
    summary="Add a new profanity word to the dictionary",
)
def add_word(payload: ProfanityWordCreate, db: Session = Depends(get_db)):
    """
    Insert a new profanity word with its category and severity.
    Returns 409 if the word already exists.
    """
    try:
        return create_word(payload, db)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
