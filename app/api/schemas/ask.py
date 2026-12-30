from typing import Annotated

from pydantic import BaseModel, StringConstraints

from app.generation.verify import VerifiedStatement


class AskRequest(BaseModel):
    """Request body for POST /ask."""

    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
    ]
    doc_id: Annotated[str, StringConstraints(min_length=1, max_length=64)]


class AskResponse(BaseModel):
    """Response body for POST /ask. Contains only statements with a verified citation."""

    sufficient_evidence: bool
    statements: list[VerifiedStatement]
    rejected_count: int
