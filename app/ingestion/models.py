from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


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
        return "\n\n".join(page.text for page in self.pages)
