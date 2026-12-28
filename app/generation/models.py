"""Data models for the answer the LLM must return."""

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """Evidence for one statement: a passage number and the exact words used."""

    passage: int = Field(description="Number of the passage that supports the statement.")
    quote: str = Field(description="Exact words copied from that passage, without changes.")


class Statement(BaseModel):
    """One claim in the answer, with the evidence that supports it."""

    text: str = Field(description="One claim that answers part of the question.")
    citations: list[Citation] = Field(description="Evidence for this claim; at least one.")


class GeneratedAnswer(BaseModel):
    """An answer built only from the numbered passages."""

    sufficient_evidence: bool = Field(
        description="True only if the passages contain enough information to answer."
    )
    statements: list[Statement] = Field(
        description="The answer as separate claims; empty if evidence is insufficient."
    )
