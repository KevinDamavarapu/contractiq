import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_answer_service, get_current_user, get_user_store
from app.api.schemas.ask import AskRequest, AskResponse
from app.generation.service import AnswerService
from app.storage.user_store import User, UserStore

logger = logging.getLogger(__name__)
router = APIRouter(tags=["ask"])


@router.post("/ask")
def ask(
    request: AskRequest,
    user: Annotated[User, Depends(get_current_user)],
    users: Annotated[UserStore, Depends(get_user_store)],
    service: Annotated[AnswerService, Depends(get_answer_service)],
) -> AskResponse:
    """Answer a question about one of the user's contracts, with citations."""
    logger.info("user_id=%d doc_id=%r", user.id, request.doc_id)
    if not users.can_access(user.id, request.doc_id):
        raise HTTPException(status_code=404, detail="Contract not found.")
    answer = service.answer(request.question, doc_id=request.doc_id)
    return AskResponse(
        sufficient_evidence=answer.sufficient_evidence,
        statements=answer.statements,
        rejected_count=len(answer.rejected),
    )
