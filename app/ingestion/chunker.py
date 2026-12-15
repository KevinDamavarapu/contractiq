"""Split a LoadedDocument into overlapping, size-bounded Chunks.

Works on (start, end) offsets into full_text instead of copied strings, so
every chunk's position in the original document is always known exactly.
"""

import re
from bisect import bisect_right
from collections import deque
from itertools import pairwise

from app.ingestion.models import PAGE_SEPARATOR, Chunk, LoadedDocument

Span = tuple[int, int]

# Tried in order: paragraph, sentence end, line, word. If none fits -> hard cut.
SEPARATORS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\n\n"),
    re.compile(r"[.;]\s+"),
    re.compile(r"\n"),
    re.compile(r" +"),
)


def chunk_document(
    doc: LoadedDocument, chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[Chunk]:
    """Chunk a document. chunk_size and chunk_overlap are in characters."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    text = doc.full_text
    pieces = _split(text, 0, len(text), SEPARATORS, chunk_size)
    page_starts = _page_starts(doc)

    chunks: list[Chunk] = []
    for start, end in _merge(pieces, chunk_size, chunk_overlap):
        start, end = _strip(text, start, end)
        if start == end:
            continue  # whitespace-only span
        chunks.append(
            Chunk(
                doc_id=doc.doc_id,
                chunk_index=len(chunks),
                text=text[start:end],
                start_char=start,
                end_char=end,
                page_start=_page_at(doc, page_starts, start),
                page_end=_page_at(doc, page_starts, end - 1),
            )
        )
    return chunks


def _split(
    text: str, start: int, end: int, separators: tuple[re.Pattern[str], ...], max_size: int
) -> list[Span]:
    """Recursively cut text[start:end] into contiguous spans of at most max_size."""
    if end - start <= max_size:
        return [(start, end)]
    if not separators:
        return [(i, min(i + max_size, end)) for i in range(start, end, max_size)]

    pattern, rest = separators[0], separators[1:]
    cuts = [m.end() for m in pattern.finditer(text, start, end) if m.end() < end]
    if not cuts:
        return _split(text, start, end, rest, max_size)

    spans: list[Span] = []
    for a, b in pairwise([start, *cuts, end]):
        spans.extend(_split(text, a, b, rest, max_size))
    return spans


def _merge(pieces: list[Span], chunk_size: int, chunk_overlap: int) -> list[Span]:
    """Greedily join adjacent pieces up to chunk_size, carrying a tail as overlap."""
    merged: list[Span] = []
    window: deque[Span] = deque()
    for piece in pieces:
        if window and piece[1] - window[0][0] > chunk_size:
            merged.append((window[0][0], window[-1][1]))
            while window and (
                window[-1][1] - window[0][0] > chunk_overlap or piece[1] - window[0][0] > chunk_size
            ):
                window.popleft()
        window.append(piece)
    if window:
        merged.append((window[0][0], window[-1][1]))
    return merged


def _strip(text: str, start: int, end: int) -> Span:
    """Shrink a span past leading/trailing whitespace (like str.strip, but on offsets)."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _page_starts(doc: LoadedDocument) -> list[int]:
    """Offset in full_text where each page begins."""
    starts, pos = [], 0
    for page in doc.pages:
        starts.append(pos)
        pos += len(page.text) + len(PAGE_SEPARATOR)
    return starts


def _page_at(doc: LoadedDocument, page_starts: list[int], offset: int) -> int | None:
    """Page number containing offset (None for DOCX/TXT)."""
    return doc.pages[bisect_right(page_starts, offset) - 1].page_number
