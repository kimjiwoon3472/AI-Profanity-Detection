# app/schemas/schemas.py
# Pydantic schemas for request validation and response serialization

from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


# ── Prediction ────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    """Request body for POST /predict"""
    text: str = Field(..., min_length=1, description="The sentence to analyse")

    model_config = {"json_schema_extra": {"example": {"text": "You are such an idiot"}}}


class PredictResponse(BaseModel):
    """Response body for POST /predict"""
    original_text: str
    is_profanity: bool
    converted_text: Optional[str] = None

    model_config = {"from_attributes": True}


# ── Conversation history ───────────────────────────────────────────────────────

class ConversationResponse(BaseModel):
    """Full conversation record returned from history endpoints"""
    id: int
    original_text: str
    converted_text: Optional[str]
    is_profanity: bool
    created_at: datetime

    model_config = {"from_attributes": True}


# ── Profanity word dictionary ─────────────────────────────────────────────────

class ProfanityWordCreate(BaseModel):
    """Request body for POST /profanity-words"""
    word: str = Field(..., min_length=1, description="The offensive word to add")
    category: str = Field(default="general", description="Category, e.g. insult, slur, curse")
    severity: float = Field(default=0.5, ge=0.0, le=1.0, description="Severity score 0.0–1.0")

    model_config = {
        "json_schema_extra": {
            "example": {"word": "jerk", "category": "insult", "severity": 0.4}
        }
    }


class ProfanityWordResponse(BaseModel):
    """Profanity word record returned from the API"""
    id: int
    word: str
    category: str
    severity: float

    model_config = {"from_attributes": True}
