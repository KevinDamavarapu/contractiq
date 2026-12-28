from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import get_answer_service
from app.api.schemas.ask import AskRequest, AskResponse
from app.generation.service import AnswerService

router = APIRouter(tags=["ask"])


@router.post("/ask")
def ask(
    request: AskRequest, service: Annotated[AnswerService, Depends(get_answer_service)]
) -> AskResponse:
    """Answer a question about the indexed contracts, with citations."""
    answer = service.answer(request.question, doc_id=request.doc_id)
    return AskResponse(
        sufficient_evidence=answer.sufficient_evidence,
        statements=answer.statements,
        rejected_count=len(answer.rejected),
    )
