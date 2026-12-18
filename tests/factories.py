import io

from docx import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.ingestion.models import Chunk

_FONT = DictionaryObject(
    {
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    }
)


def make_pdf(pages: list[str], password: str | None = None) -> bytes:
    """Build a PDF in memory: one page per string, '\\n' starts a new line."""
    writer = PdfWriter()
    for page_text in pages:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): _FONT})}
        )
        lines = "".join(f"({line}) Tj T* " for line in page_text.splitlines())
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 14 TL 72 720 Td {lines}ET".encode())
        page.replace_contents(stream)
    if password:
        writer.encrypt(password, algorithm="AES-256")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def make_docx(paragraphs: list[str], table: list[list[str]] | None = None) -> bytes:
    """Build a DOCX in memory: paragraphs, then an optional table (rows of cells)."""
    document = Document()
    for text in paragraphs:
        document.add_paragraph(text)
    if table:
        word_table = document.add_table(rows=len(table), cols=len(table[0]))
        for r, row in enumerate(table):
            for c, cell_text in enumerate(row):
                word_table.cell(r, c).text = cell_text
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def make_chunks(doc_id: str, count: int, with_pages: bool = True) -> list[Chunk]:
    """Build valid chunks directly, without loading or chunking a real document."""
    chunks = []
    for i in range(count):
        text = f"Clause {i} of {doc_id}."
        start = i * 100
        page = 1 if with_pages else None
        chunks.append(
            Chunk(
                doc_id=doc_id,
                chunk_index=i,
                text=text,
                start_char=start,
                end_char=start + len(text),
                page_start=page,
                page_end=page,
            )
        )
    return chunks


def fake_vectors(count: int) -> list[list[float]]:
    """Small distinct vectors; the store does not care where vectors come from."""
    return [[1.0, float(i), 0.5] for i in range(count)]
