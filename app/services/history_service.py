# app/services/history_service.py
# CRUD helpers for the Conversation table.

from sqlalchemy.orm import Session
from typing import List, Optional
from app.models.models import Conversation


def get_all_conversations(db: Session) -> List[Conversation]:
    """Return every conversation record, newest first."""
    return db.query(Conversation).order_by(Conversation.created_at.desc()).all()


def get_conversation_by_id(conversation_id: int, db: Session) -> Optional[Conversation]:
    """Return a single conversation by primary key, or None if not found."""
    return db.query(Conversation).filter(Conversation.id == conversation_id).first()
