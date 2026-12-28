import unicodedata


def normalize_with_offsets(text: str) -> tuple[str, list[int]]:
    """Normalize text for matching, remembering where each output character came from.

    NFKC + lowercase, every whitespace run collapsed to one space, ends stripped.
    offsets[i] is the index in text of the character that produced normalized[i].
    """
    chars: list[str] = []
    offsets: list[int] = []
    for i, original in enumerate(text):
        for ch in unicodedata.normalize("NFKC", original).lower():
            if ch.isspace():
                if chars and chars[-1] != " ":
                    chars.append(" ")
                    offsets.append(i)
            else:
                chars.append(ch)
                offsets.append(i)
    if chars and chars[-1] == " ":
        chars.pop()
        offsets.pop()
    return "".join(chars), offsets


def find_spans(text: str, passage: str) -> list[tuple[int, int]]:
    """Every place passage occurs in text, ignoring case, Unicode form and whitespace.

    Spans are (start, end) character offsets into the original text, end exclusive.
    """
    needle, _ = normalize_with_offsets(passage)
    if not needle:
        return []
    haystack, offsets = normalize_with_offsets(text)
    spans = []
    pos = haystack.find(needle)
    while pos != -1:
        last = pos + len(needle) - 1
        spans.append((offsets[pos], offsets[last] + 1))
        pos = haystack.find(needle, pos + 1)
    return spans
