from pydantic import BaseModel, ConfigDict


class SearchResult(BaseModel):
    """One retrieved chunk. Higher score means more relevant, for every retriever."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    filename: str
    text: str
    score: float
    start_char: int
    end_char: int
    page_start: int | None = None
    page_end: int | None = None
