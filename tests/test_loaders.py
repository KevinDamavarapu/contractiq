import pytest

from app.ingestion.errors import (
    CorruptDocumentError,
    EmptyDocumentError,
    EncryptedDocumentError,
    UnsupportedFileTypeError,
)
from app.ingestion.loaders import load_document, load_document_bytes
from tests.factories import make_docx, make_pdf


def test_pdf_keeps_original_page_numbers_when_skipping_empty_pages():
    doc = load_document_bytes(make_pdf(["First", "", "Third"]), "c.pdf")
    assert [p.page_number for p in doc.pages] == [1, 3]


def test_pdf_strips_page_number_lines():
    doc = load_document_bytes(make_pdf(["1\nThe Licensee shall pay\nPage 1 of 9"]), "c.pdf")
    assert doc.pages[0].text == "The Licensee shall pay"


def test_password_protected_pdf_raises_encrypted_error():
    with pytest.raises(EncryptedDocumentError):
        load_document_bytes(make_pdf(["Secret"], password="pw"), "c.pdf")


def test_pdf_with_no_text_raises_empty_error():
    with pytest.raises(EmptyDocumentError, match="scanned"):
        load_document_bytes(make_pdf(["", ""]), "c.pdf")


def test_same_bytes_give_same_doc_id():
    data = make_docx(["Hello"])
    assert load_document_bytes(data, "a.docx").doc_id == load_document_bytes(data, "b.docx").doc_id


@pytest.mark.parametrize("filename", ["c.doc", "c.xlsx", "c"])
def test_unsupported_file_type_raises(filename):
    with pytest.raises(UnsupportedFileTypeError):
        load_document_bytes(b"data", filename)


def test_load_document_reads_from_disk(tmp_path):
    path = tmp_path / "contract.txt"
    path.write_bytes(b"The Licensee shall pay.")
    assert load_document(path).filename == "contract.txt"


def test_docx_table_rows_are_joined_with_pipes():
    data = make_docx(["Fees"], table=[["Setup", "USD 500"]])
    doc = load_document_bytes(data, "x.docx")
    assert "Setup | USD 500" in doc.full_text


def test_docx_pages_have_no_page_number():
    data = make_docx(["Hello"])
    doc = load_document_bytes(data, "x.docx")
    assert all(page.page_number is None for page in doc.pages)


def test_non_zip_docx_raises_corrupt_error():
    with pytest.raises(CorruptDocumentError):
        load_document_bytes(b"not a zip", "x.docx")
