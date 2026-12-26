"""M3 experiment: how chunk size and overlap affect keeping CUAD clauses intact."""

import json
import re
import statistics
import unicodedata
from pathlib import Path

from app.ingestion.chunker import chunk_document
from app.ingestion.loaders import load_document

SAMPLE_DIR = Path("data/sample")
CUAD_JSON = Path("data/raw/CUAD_v1/CUAD_v1.json")
CHUNK_SIZES = [250, 500, 750, 1000, 1500, 2000]
OVERLAP_RATIOS = [0.0, 0.1, 0.2]
WHITESPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Make PDF-extracted text and CUAD's text comparable."""
    return WHITESPACE.sub(" ", unicodedata.normalize("NFKC", text)).strip().lower()


def load_clauses() -> dict[str, list[str]]:
    """CUAD answer texts per contract title, normalized and de-duplicated."""
    data = json.loads(CUAD_JSON.read_text(encoding="utf-8"))["data"]
    clauses = {}
    for entry in data:
        answers = {
            normalize(a["text"]) for qa in entry["paragraphs"][0]["qas"] for a in qa["answers"]
        }
        clauses[entry["title"]] = sorted(a for a in answers if a)
    return clauses


def main() -> None:
    clauses_by_title = load_clauses()
    docs = []
    for path in sorted(p for p in SAMPLE_DIR.iterdir() if p.suffix.lower() == ".pdf"):
        if path.stem not in clauses_by_title:
            print(f"skipped (no CUAD labels): {path.name}")
            continue
        doc = load_document(path)
        full = normalize(doc.full_text)
        found = [c for c in clauses_by_title[path.stem] if c in full]
        docs.append((doc, found, len(clauses_by_title[path.stem])))

    total = sum(n for _, _, n in docs)
    located = sum(len(found) for _, found, _ in docs)
    lengths = [len(c) for _, found, _ in docs for c in found]
    print(f"clauses: {located}/{total} located in extracted text ({located / total:.0%})")
    print(f"clause length: median {statistics.median(lengths)}, max {max(lengths)}\n")
    print("size overlap chunks  index_x  intact  clause_share")
    for size in CHUNK_SIZES:
        for ratio in OVERLAP_RATIOS:
            overlap = int(size * ratio)
            n_chunks = intact = 0
            chunk_chars = doc_chars = 0
            shares = []
            for doc, found, _ in docs:
                chunks = [normalize(c.text) for c in chunk_document(doc, size, overlap)]
                n_chunks += len(chunks)
                chunk_chars += sum(len(c) for c in chunks)
                doc_chars += len(normalize(doc.full_text))
                for clause in found:
                    holders = [c for c in chunks if clause in c]
                    if holders:
                        intact += 1
                        shares.append(len(clause) / min(len(c) for c in holders))
            print(
                f"{size:4} {overlap:7} {n_chunks:6} {chunk_chars / doc_chars:8.2f}"
                f" {intact / located:7.0%} {statistics.median(shares):13.0%}"
            )


if __name__ == "__main__":
    main()
