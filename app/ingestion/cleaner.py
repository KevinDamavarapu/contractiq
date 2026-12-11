import re
import unicodedata

_HORIZONTAL_WS = re.compile(r"[ \t]+")
_PAGE_NUMBER_LINE = re.compile(r"^(?:page\s+)?\d{1,4}(?:\s+of\s+\d{1,4})?$", re.IGNORECASE)
_EXCESS_BLANK_LINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalize extracted text without changing its meaning."""
    text = unicodedata.normalize("NFKC", text)

    lines = [_HORIZONTAL_WS.sub(" ", line).strip() for line in text.splitlines()]

    content = [i for i, line in enumerate(lines) if line]
    if content:
        for i in (content[0], content[-1]):
            if _PAGE_NUMBER_LINE.match(lines[i]):
                lines[i] = ""

    text = "\n".join(lines)
    text = _EXCESS_BLANK_LINES.sub("\n\n", text)
    return text.strip()
