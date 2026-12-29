"""M6 experiment: does ContractIQ answer when it should and refuse when it should?"""

import json

from app.core.config import Settings
from app.evaluation.cuad import build_queries
from app.ingestion.chunker import chunk_document
from app.ingestion.loaders import load_document
from experiments.m4_retrieval_comparison import CUAD_JSON, SAMPLE_DIR, eval_settings
from experiments.m6_run import load_records, output_path


def relevant_chunks(settings: Settings) -> dict[tuple[str, str], frozenset[str]]:
    """The chunks holding the lawyers' answer, by (doc_id, category), where it was located."""
    entries = {e["title"]: e for e in json.loads(CUAD_JSON.read_text(encoding="utf-8"))["data"]}
    relevant = {}
    for path in sorted(SAMPLE_DIR.iterdir()):
        if path.stem not in entries:
            continue
        doc = load_document(path)
        chunks = chunk_document(doc, settings.chunk_size, settings.chunk_overlap)
        for query in build_queries(entries[path.stem], doc.doc_id, doc.full_text, chunks):
            relevant[query.doc_id, query.category] = query.relevant_chunk_ids
    return relevant


def refusal_reason(record: dict, relevant: dict[tuple[str, str], frozenset[str]]) -> str:
    """Why an answerable question was refused: retrieval, Claude, or impossible to tell."""
    expected = relevant.get((record["case"]["doc_id"], record["case"]["category"]))
    if expected is None:
        return "answer not located in the PDF text"
    seen = {passage["chunk_id"] for passage in record["answer"]["passages"]}
    return "Claude saw the passage" if seen & expected else "retrieval missed the passage"


def main() -> None:
    settings = eval_settings()
    records = load_records(output_path(settings))
    answerable = [r for r in records if r["case"]["expected"]]
    unanswerable = [r for r in records if not r["case"]["expected"]]
    missed = [r for r in answerable if not r["answer"]["sufficient_evidence"]]
    refused = [r for r in unanswerable if not r["answer"]["sufficient_evidence"]]

    answered = len(answerable) - len(missed)
    print(f"answerable:   {answered}/{len(answerable)} answered ({answered / len(answerable):.0%})")
    share = len(refused) / len(unanswerable)
    print(f"unanswerable: {len(refused)}/{len(unanswerable)} refused ({share:.0%})")

    relevant = relevant_chunks(settings)
    print("\nAnswerable questions that were refused:")
    for record in sorted(missed, key=lambda r: refusal_reason(r, relevant)):
        contract = record["answer"]["passages"][0]["filename"][:20]
        reason = refusal_reason(record, relevant)
        print(f"  {reason:35} {contract:21} {record['case']['category']}")


if __name__ == "__main__":
    main()
