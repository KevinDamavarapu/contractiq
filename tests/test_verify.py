import pytest

from app.generation.models import Citation, GeneratedAnswer, Statement
from app.generation.verify import verify_answer, verify_citation
from app.retrieval.models import SearchResult

DOCUMENT = "Fees are due monthly. This Agreement is governed by\nthe laws of Delaware."


def make_result(index: int, start: int, end: int) -> SearchResult:
    return SearchResult(
        chunk_id=f"doc:{index}",
        doc_id="doc",
        filename="a.pdf",
        text=DOCUMENT[start:end],
        score=1.0,
        start_char=start,
        end_char=end,
        page_start=index + 1,
        page_end=index + 1,
    )


RESULTS = [make_result(0, 0, 21), make_result(1, 22, len(DOCUMENT))]
GOOD = Citation(passage=2, quote="governed by the laws of Delaware")
INVENTED = Citation(passage=2, quote="governed by the laws of Texas")


def answer_with(*citation_lists: list[Citation], sufficient: bool = True) -> GeneratedAnswer:
    statements = [Statement(text=f"claim {i}", citations=c) for i, c in enumerate(citation_lists)]
    return GeneratedAnswer(sufficient_evidence=sufficient, statements=statements)


def test_quote_is_mapped_to_its_chunk_page_and_document_position():
    verified = verify_citation(GOOD, RESULTS)
    assert verified.chunk_id == "doc:1"
    assert verified.page_start == 2
    assert verified.quote == "governed by\nthe laws of Delaware"
    assert DOCUMENT[verified.start_char : verified.end_char] == verified.quote


@pytest.mark.parametrize("passage", [-1, 0, 3])
def test_passage_that_was_not_sent_is_rejected(passage):
    assert verify_citation(Citation(passage=passage, quote="Fees"), RESULTS) is None


def test_invented_empty_or_misattributed_quotes_are_rejected():
    assert verify_citation(INVENTED, RESULTS) is None
    assert verify_citation(Citation(passage=2, quote=" "), RESULTS) is None
    assert verify_citation(Citation(passage=1, quote=GOOD.quote), RESULTS) is None


def test_statement_keeps_only_its_verified_citations():
    answer = verify_answer(answer_with([INVENTED, GOOD]), RESULTS)
    assert len(answer.statements[0].citations) == 1
    assert answer.rejected == []


def test_statement_without_verified_citation_is_removed():
    answer = verify_answer(answer_with([GOOD], [INVENTED], []), RESULTS)
    assert [s.text for s in answer.statements] == ["claim 0"]
    assert answer.rejected == ["claim 1", "claim 2"]
    assert answer.sufficient_evidence is True


def test_answer_with_nothing_verified_becomes_insufficient():
    answer = verify_answer(answer_with([INVENTED]), RESULTS)
    assert answer.sufficient_evidence is False
    assert answer.statements == []


def test_refusal_stays_a_refusal():
    assert verify_answer(answer_with(sufficient=False), RESULTS).sufficient_evidence is False
    contradictory = verify_answer(answer_with([GOOD], sufficient=False), RESULTS)
    assert contradictory.sufficient_evidence is False
    assert contradictory.rejected == ["claim 0"]
