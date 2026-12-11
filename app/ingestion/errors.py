class IngestionError(Exception):
    """Base class for all document ingestion failures."""


class UnsupportedFileTypeError(IngestionError):
    """The file extension is not one ContractIQ can ingest."""


class EmptyDocumentError(IngestionError):
    """The file has no extractable text (empty, whitespace-only or scanned)."""


class EncryptedDocumentError(IngestionError):
    """The file is password-protected."""


class CorruptDocumentError(IngestionError):
    """The file is damaged or not valid for its format."""
