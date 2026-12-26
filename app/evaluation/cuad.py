import re
import unicodedata

from pydantic import BaseModel, ConfigDict

from app.evaluation.spans import find_spans
from app.ingestion.models import Chunk

_DETAILS = re.compile(r"Details:\s*(.*)", re.DOTALL)
_WHITESPACE = re.compile(r"\s+")


class EvalQuery(BaseModel):
    """One labelled question: the chunks of doc_id that hold its answer are known."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    category: str
    query: str
    relevant_chunk_ids: frozenset[str]


def query_from_question(question: str) -> str:
    """The plain-language Details part of CUAD's templated question, cleaned up."""
    match = _DETAILS.search(question)
    if match is None:
        raise ValueError(f"CUAD question has no Details part: {question[:80]!r}")
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFKC", match.group(1))).strip()


def build_queries(entry: dict, doc_id: str, full_text: str, chunks: list[Chunk]) -> list[EvalQuery]:
    """Labelled queries for one CUAD contract, from the chunks its text was split into.

    Each answer passage is matched to its occurrence in full_text nearest the position CUAD
    marked; a chunk is relevant if it overlaps one of those spans.
    Questions with no answer, or whose answers cannot be found in full_text, are left out.
    """
    paragraph = entry["paragraphs"][0]
    # CUAD's offsets are into its own copy of the text; scale them to estimate where in
    # full_text each answer should be.
    scale = len(full_text) / max(len(paragraph["context"]), 1)
    queries = []
    for qa in paragraph["qas"]:
        spans = []
        for answer in qa["answers"]:
            found = find_spans(full_text, answer["text"])
            if found:
                expected = answer["answer_start"] * scale
                spans.append(min(found, key=lambda span: abs(span[0] - expected)))
        relevant = frozenset(
            chunk.chunk_id
            for chunk in chunks
            if any(chunk.start_char < end and start < chunk.end_char for start, end in spans)
        )
        if not relevant:
            continue
        queries.append(
            EvalQuery(
                doc_id=doc_id,
                category=qa["id"].rsplit("__", 1)[-1],
                query=query_from_question(qa["question"]),
                relevant_chunk_ids=relevant,
            )
        )
    return queries
