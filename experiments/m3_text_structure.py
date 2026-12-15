"""M3 experiment: measure paragraph and line structure of the sample contracts."""

import re
import statistics
from pathlib import Path

from app.ingestion.loaders import load_document

SAMPLE_DIR = Path("data/sample")
LINE_END_PUNCTUATION = re.compile(r"[.;:,)\]]\s*$")


def main() -> None:
    paths = sorted(p for p in SAMPLE_DIR.iterdir() if p.suffix.lower() == ".pdf")
    docs = [load_document(p) for p in paths]

    paragraphs = [p for d in docs for p in d.full_text.split("\n\n") if p.strip()]
    lengths = sorted(len(p) for p in paragraphs)
    lines = [line for d in docs for line in d.full_text.splitlines() if line.strip()]
    wrapped = [line for line in lines if not LINE_END_PUNCTUATION.search(line)]

    print(f"documents:  {len(docs)}")
    print(f"paragraphs: {len(paragraphs)}")
    print(f"  median length: {statistics.median(lengths)}")
    print(f"  90th pct:      {lengths[int(0.9 * len(lengths))]}")
    print(f"  longest:       {lengths[-1]}")
    print(f"lines: {len(lines)}, median length {statistics.median(len(x) for x in lines)}")
    print(f"lines ending mid-sentence: {len(wrapped)} ({len(wrapped) / len(lines):.0%})")


if __name__ == "__main__":
    main()
