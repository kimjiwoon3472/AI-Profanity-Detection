# app/routers/history.py
# GET /history and GET /history/{id}

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List
from app.database import get_db
from app.schemas.schemas import ConversationResponse
from app.services.history_service import get_all_conversations, get_conversation_by_id

router = APIRouter(prefix="/history", tags=["History"])


@router.get(
    "",
    response_model=List[ConversationResponse],
    summary="Retrieve all conversation history",
)
def list_history(db: Session = Depends(get_db)):
    """Return every analysed conversation, most recent first."""
    return get_all_conversations(db)


@router.get(
    "/{conversation_id}",
    response_model=ConversationResponse,
    summary="Retrieve a single conversation by ID",
)
def get_history(conversation_id: int, db: Session = Depends(get_db)):
    """Return a specific conversation record, or 404 if not found."""
    record = get_conversation_by_id(conversation_id, db)
    if not record:
        raise HTTPException(
            status_code=404,
            detail=f"Conversation with id={conversation_id} not found.",
        )
    return record
