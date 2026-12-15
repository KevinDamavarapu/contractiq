from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

PAGE_SEPARATOR = "\n\n"


class FileType(StrEnum):
    """File formats ContractIQ can ingest."""

    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"


class Page(BaseModel):
    """Text from one page of a document.

    page_number is 1-based for paginated formats (PDF) and None for
    formats that have no fixed pages (DOCX, TXT).
    """

    model_config = ConfigDict(frozen=True)

    page_number: int | None = Field(default=None, ge=1)
    text: str


class LoadedDocument(BaseModel):
    """A source document after loading and cleaning, ready for chunking."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    filename: str
    file_type: FileType
    pages: tuple[Page, ...] = Field(min_length=1)

    @property
    def full_text(self) -> str:
        """All page texts joined, separated by blank lines."""
        return PAGE_SEPARATOR.join(page.text for page in self.pages)


class Chunk(BaseModel):
    """A contiguous slice of a document's full_text, the unit we embed and retrieve.

    Offsets follow Python slicing: text == document.full_text[start_char:end_char]
    (start inclusive, end exclusive). page_start/page_end are None for formats
    without fixed pages (DOCX, TXT).
    """

    model_config = ConfigDict(frozen=True)

    doc_id: str
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)

    @property
    def chunk_id(self) -> str:
        """Stable ID: same document bytes + same chunking settings -> same IDs."""
        return f"{self.doc_id}:{self.chunk_index}"

    @model_validator(mode="after")
    def _check_consistency(self) -> "Chunk":
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")
        if self.end_char - self.start_char != len(self.text):
            raise ValueError("text length must equal end_char - start_char")
        if (self.page_start is None) != (self.page_end is None):
            raise ValueError("page_start and page_end must both be set or both be None")
        if self.page_start is not None and self.page_end < self.page_start:
            raise ValueError("page_end must be >= page_start")
        return self
