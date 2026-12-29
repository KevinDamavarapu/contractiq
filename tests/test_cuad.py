import pytest

from app.evaluation.cuad import build_answer_cases, build_queries, query_from_question
from app.ingestion.models import Chunk

QUESTION = (
    'Highlight the parts (if any) of this contract related to "Governing Law" that should be'
    " reviewed by a lawyer. Details: Which state/country's law governs the\u00a0interpretation"
    " of the contract?"
)

# Every test text is built from 20-character pieces, so chunk i covers [20 * i, 20 * i + 20).
FULL_TEXT = "Payment is due soon." + "Governed by Delaware" + " law. Notice: 30 day"
REPEATED = "Notice to Licensee. " + "Payment is due now. " + "Notice to Licensee. "


def make_chunks(text: str) -> list[Chunk]:
    return [
        Chunk(
            doc_id="doc-a",
            chunk_index=i,
            text=text[start : start + 20],
            start_char=start,
            end_char=start + 20,
            page_start=1,
            page_end=1,
        )
        for i, start in enumerate(range(0, len(text), 20))
    ]


def qa(category: str, *answers: str | tuple[str, int]) -> dict:
    """A CUAD question; an answer is its text, or (text, answer_start) to say where CUAD put it."""
    pairs = [a if isinstance(a, tuple) else (a, 0) for a in answers]
    return {
        "id": f"contract__{category}",
        "question": QUESTION,
        "answers": [{"text": text, "answer_start": start} for text, start in pairs],
    }


def queries_for(text: str, *qas: dict):
    entry = {"title": "contract", "paragraphs": [{"context": text, "qas": list(qas)}]}
    return build_queries(entry, "doc-a", text, make_chunks(text))


def test_query_is_the_cleaned_details_text():
    assert query_from_question(QUESTION) == (
        "Which state/country's law governs the interpretation of the contract?"
    )


def test_query_from_question_without_details_raises():
    with pytest.raises(ValueError):
        query_from_question("Highlight the parts related to X.")


def test_answer_inside_one_chunk_marks_that_chunk_relevant():
    [query] = queries_for(FULL_TEXT, qa("Payment", "payment is due"))

    assert query.relevant_chunk_ids == {"doc-a:0"}
    assert query.category == "Payment"
    assert query.doc_id == "doc-a"


def test_answer_crossing_a_chunk_boundary_marks_both_chunks():
    [query] = queries_for(FULL_TEXT, qa("Governing Law", ("Delaware law", 32)))

    assert query.relevant_chunk_ids == {"doc-a:1", "doc-a:2"}


def test_all_answers_of_a_question_count():
    [query] = queries_for(FULL_TEXT, qa("Mixed", "payment is due", ("notice: 30", 46)))

    assert query.relevant_chunk_ids == {"doc-a:0", "doc-a:2"}


@pytest.mark.parametrize(("answer_start", "expected"), [(0, "doc-a:0"), (40, "doc-a:2")])
def test_repeated_answer_text_uses_the_occurrence_cuad_marked(answer_start, expected):
    [query] = queries_for(REPEATED, qa("Notice", ("Notice to Licensee", answer_start)))

    assert query.relevant_chunk_ids == {expected}


def test_questions_without_located_answers_are_left_out():
    assert queries_for(FULL_TEXT, qa("Unanswered"), qa("Not In Text", "indemnification")) == []


def cases_for(*qas: dict):
    entry = {"title": "contract", "paragraphs": [{"context": FULL_TEXT, "qas": list(qas)}]}
    return build_answer_cases(entry, "doc-a")


def test_answered_question_becomes_an_answerable_case():
    [case] = cases_for(qa("Mixed", "Payment is due", "Notice: 30 day"))

    assert case.answerable
    assert case.expected == ("Payment is due", "Notice: 30 day")
    assert case.doc_id == "doc-a"
    assert case.category == "Mixed"
    assert case.question == "Which state/country's law governs the interpretation of the contract?"


def test_question_without_answers_is_kept_as_unanswerable():
    [case] = cases_for(qa("Insurance"))

    assert not case.answerable
    assert case.expected == ()


def test_category_that_is_not_a_standalone_question_is_skipped():
    cases = cases_for(qa("Competitive Restriction Exception", "Payment is due"), qa("Insurance"))

    assert [case.category for case in cases] == ["Insurance"]
