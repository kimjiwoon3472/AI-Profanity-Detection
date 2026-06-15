# app/models/models.py
# SQLAlchemy ORM models — defines the database table schemas

from sqlalchemy import Column, Integer, String, Boolean, DateTime, Float
from sqlalchemy.sql import func
from app.database import Base


class Conversation(Base):
    """
    Stores each text analysis request.
    - original_text: the user's input
    - converted_text: the polite version (only set if profanity detected)
    - is_profanity: True if the ML model classified it as offensive
    - created_at: timestamp auto-set on row creation
    """
    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, index=True)
    original_text = Column(String, nullable=False)
    converted_text = Column(String, nullable=True)
    is_profanity = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class ProfanityWord(Base):
    """
    A dictionary of known profanity words, with metadata.
    - word: the offensive term
    - category: type of profanity (e.g. 'insult', 'slur', 'curse')
    - severity: float score 0.0 (mild) to 1.0 (severe)
    """
    __tablename__ = "profanity_words"

    id = Column(Integer, primary_key=True, index=True)
    word = Column(String, unique=True, nullable=False, index=True)
    category = Column(String, nullable=False, default="general")
    severity = Column(Float, nullable=False, default=0.5)
