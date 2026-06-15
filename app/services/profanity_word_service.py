# app/services/profanity_word_service.py
# CRUD helpers for the ProfanityWord dictionary table.

from sqlalchemy.orm import Session
from typing import List, Optional
from app.models.models import ProfanityWord
from app.schemas.schemas import ProfanityWordCreate


def get_all_words(db: Session) -> List[ProfanityWord]:
    """Return all stored profanity words ordered alphabetically."""
    return db.query(ProfanityWord).order_by(ProfanityWord.word).all()


def get_word_by_id(word_id: int, db: Session) -> Optional[ProfanityWord]:
    return db.query(ProfanityWord).filter(ProfanityWord.id == word_id).first()


def create_word(payload: ProfanityWordCreate, db: Session) -> ProfanityWord:
    """
    Insert a new profanity word.
    Raises ValueError if the word already exists (unique constraint).
    """
    existing = db.query(ProfanityWord).filter(
        ProfanityWord.word == payload.word.lower().strip()
    ).first()
    if existing:
        raise ValueError(f"Word '{payload.word}' already exists in the dictionary.")

    word = ProfanityWord(
        word=payload.word.lower().strip(),
        category=payload.category,
        severity=payload.severity,
    )
    db.add(word)
    db.commit()
    db.refresh(word)
    return word


def seed_default_words(db: Session):
    """
    Populate the profanity_words table with a starter dictionary on first run.
    Skips any words that already exist.
    """
    default_words = [
        {"word": "씨발",    "category": "insult",  "severity": 0.6},
        {"word": "병신아",   "category": "insult",  "severity": 0.5},
        {"word": "좆까",    "category": "insult",  "severity": 0.7},
        {"word": "닥쳐",     "category": "insult",  "severity": 0.4},
        {"word": "장애야",    "category": "insult",  "severity": 0.5},
        {"word": "고아새끼야",     "category": "insult",  "severity": 0.4},
        {"word": "씨발련아",     "category": "insult",  "severity": 0.4},
        {"word": "썅",     "category": "curse",   "severity": 0.3},
        {"word": "썅련아",     "category": "curse",   "severity": 0.3},
        {"word": "개새끼야",     "category": "vulgar",  "severity": 0.4},
        {"word": "병신새끼야", "category": "insult",  "severity": 0.5},
        {"word": "꺼져",  "category": "insult",  "severity": 0.6},
        {"word": "씹",     "category": "insult",  "severity": 0.3},
        {"word": "장애새끼야",  "category": "insult",  "severity": 0.6},
        {"word": "등신", "category": "vulgar",  "severity": 0.3},
    ]
    for entry in default_words:
        exists = db.query(ProfanityWord).filter(
            ProfanityWord.word == entry["word"]
        ).first()
        if not exists:
            db.add(ProfanityWord(**entry))
    db.commit()
