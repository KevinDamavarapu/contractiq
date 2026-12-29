"""M6 experiment: list the answers CUAD has no label for in a CSV, for a verdict by hand."""

import csv
from pathlib import Path

from experiments.m4_retrieval_comparison import eval_settings
from experiments.m6_run import load_records, output_path

SHEET = Path("data/eval/m6_unlabelled_answers.csv")
COLUMNS = ["contract", "category", "question", "answer", "quotes", "verdict", "note"]


def to_row(record: dict) -> dict[str, str]:
    """One spreadsheet row, with the verdict and note left for the reviewer."""
    statements = record["answer"]["statements"]
    answer = []
    quotes = []
    for number, statement in enumerate(statements, start=1):
        answer.append(f"{number}. {statement['text']}")
        for citation in statement["citations"]:
            quote = " ".join(citation["quote"].split())
            quotes.append(f"{number}. (p. {citation['page_start']}) {quote}")
    return {
        "contract": record["answer"]["passages"][0]["filename"],
        "category": record["case"]["category"],
        "question": record["case"]["question"],
        "answer": "\n".join(answer),
        "quotes": "\n".join(quotes),
        "verdict": "",
        "note": "",
    }


def main() -> None:
    records = load_records(output_path(eval_settings()))
    rows = [
        to_row(record)
        for record in records
        if not record["case"]["expected"] and record["answer"]["sufficient_evidence"]
    ]
    rows.sort(key=lambda row: (row["contract"], row["category"]))
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    try:
        # "x" fails if the file exists, so a rerun can never wipe the verdicts.
        with SHEET.open("x", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
    except FileExistsError:
        raise SystemExit(f"{SHEET} already exists; not overwriting your verdicts") from None
    print(f"{len(rows)} answers to review in {SHEET}")


if __name__ == "__main__":
    main()
