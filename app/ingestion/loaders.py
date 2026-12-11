import hashlib
import io
import zipfile
from pathlib import Path

from docx import Document
from docx.table import Table
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.ingestion.cleaner import clean_text
from app.ingestion.errors import (
    CorruptDocumentError,
    EmptyDocumentError,
    EncryptedDocumentError,
    UnsupportedFileTypeError,
)
from app.ingestion.models import FileType, LoadedDocument, Page

SUFFIX_TO_FILE_TYPE = {
    ".pdf": FileType.PDF,
    ".docx": FileType.DOCX,
    ".txt": FileType.TXT,
}

_OLE_SIGNATURE = b"\xd0\xcf\x11\xe0"


def detect_file_type(filename: str) -> FileType:
    """Map a filename's extension (case-insensitive) to a FileType."""
    suffix = Path(filename).suffix.lower()
    try:
        return SUFFIX_TO_FILE_TYPE[suffix]
    except KeyError:
        supported = ", ".join(SUFFIX_TO_FILE_TYPE)
        raise UnsupportedFileTypeError(
            f"{filename}: unsupported file type '{suffix}'. Supported: {supported}."
        ) from None


def compute_doc_id(data: bytes) -> str:
    """Content-based document ID: identical bytes always give the same ID."""
    return hashlib.sha256(data).hexdigest()


def load_document_bytes(data: bytes, filename: str) -> LoadedDocument:
    """Load a document from raw bytes (e.g. an uploaded file)."""
    file_type = detect_file_type(filename)
    if not data:
        raise EmptyDocumentError(f"{filename}: file is empty (0 bytes).")
    if file_type is FileType.TXT:
        pages = _load_txt(data, filename)
    elif file_type is FileType.PDF:
        pages = _load_pdf(data, filename)
    else:
        pages = _load_docx(data, filename)

    return LoadedDocument(
        doc_id=compute_doc_id(data),
        filename=filename,
        file_type=file_type,
        pages=pages,
    )


def load_document(path: str | Path) -> LoadedDocument:
    """Load a document from disk."""
    path = Path(path)
    return load_document_bytes(path.read_bytes(), path.name)


def _load_txt(data: bytes, filename: str) -> tuple[Page, ...]:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CorruptDocumentError(f"{filename}: not valid UTF-8 text.") from exc
    text = clean_text(text)
    if not text.strip():
        raise EmptyDocumentError(f"{filename}: contains no text.")
    return (Page(page_number=None, text=text),)


def _load_pdf(data: bytes, filename: str) -> tuple[Page, ...]:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise EncryptedDocumentError(f"{filename}: PDF is password-protected.")

        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = clean_text(page.extract_text())
            if text.strip():
                pages.append(Page(page_number=number, text=text))
    except PyPdfError as exc:
        raise CorruptDocumentError(f"{filename}: could not be read as a PDF ({exc}).") from exc

    if not pages:
        raise EmptyDocumentError(
            f"{filename}: no extractable text. It may be a scanned image; OCR is not supported."
        )
    return tuple(pages)

    return (Page(page_number=None, text=text),)


def _load_docx(data: bytes, filename: str) -> tuple[Page, ...]:
    if data.startswith(_OLE_SIGNATURE):
        raise EncryptedDocumentError(
            f"{filename}: password-protected or legacy .doc file; save it as an unprotected .docx."
        )
    try:
        document = Document(io.BytesIO(data))
    except (zipfile.BadZipFile, KeyError, ValueError) as exc:
        raise CorruptDocumentError(f"{filename}: could not be read as a DOCX ({exc}).") from exc

    blocks = []
    for item in document.iter_inner_content():
        if isinstance(item, Table):
            blocks.extend(_table_rows(item))
        else:
            blocks.append(item.text)

    text = clean_text("\n".join(blocks))
    if not text:
        raise EmptyDocumentError(f"{filename}: contains no text.")
    return (Page(page_number=None, text=text),)


def _table_rows(table: Table) -> list[str]:
    rows = []
    for row in table.rows:
        cells = []
        for cell in row.cells:
            text = cell.text.strip()
            if text and (not cells or cells[-1] != text):
                cells.append(text)
        if cells:
            rows.append(" | ".join(cells))
    return rows
