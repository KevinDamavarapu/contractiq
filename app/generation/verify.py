"""Check the LLM's citations against the passages it was given."""

from pydantic import BaseModel, ConfigDict

from app.generation.models import Citation, GeneratedAnswer
from app.retrieval.models import SearchResult
from app.text_spans import find_spans


class VerifiedCitation(BaseModel):
    """A quote found in the cited passage, with its position in the document."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    filename: str
    page_start: int | None
    page_end: int | None
    quote: str
    start_char: int
    end_char: int


class VerifiedStatement(BaseModel):
    """A claim with at least one verified citation."""

    model_config = ConfigDict(frozen=True)

    text: str
    citations: list[VerifiedCitation]


class VerifiedAnswer(BaseModel):
    """The answer after checking, the claims removed from it, and the passages the LLM saw."""

    model_config = ConfigDict(frozen=True)

    sufficient_evidence: bool
    statements: list[VerifiedStatement]
    rejected: list[str]
    passages: list[SearchResult]


def verify_citation(citation: Citation, results: list[SearchResult]) -> VerifiedCitation | None:
    """Locate the quote in the passage it cites; None if either does not exist."""
    if not 1 <= citation.passage <= len(results):
        return None
    result = results[citation.passage - 1]
    spans = find_spans(result.text, citation.quote)
    if not spans:
        return None
    start, end = spans[0]
    return VerifiedCitation(
        chunk_id=result.chunk_id,
        doc_id=result.doc_id,
        filename=result.filename,
        page_start=result.page_start,
        page_end=result.page_end,
        quote=result.text[start:end],
        start_char=result.start_char + start,
        end_char=result.start_char + end,
    )


def verify_answer(answer: GeneratedAnswer, results: list[SearchResult]) -> VerifiedAnswer:
    """Keep only statements with a verified citation; without any, evidence is insufficient."""
    statements = []
    rejected = []
    for statement in answer.statements:
        checked = [verify_citation(citation, results) for citation in statement.citations]
        citations = [citation for citation in checked if citation is not None]
        if answer.sufficient_evidence and citations:
            statements.append(VerifiedStatement(text=statement.text, citations=citations))
        else:
            rejected.append(statement.text)
    return VerifiedAnswer(
        sufficient_evidence=bool(statements),
        statements=statements,
        rejected=rejected,
        passages=results,
    )
