from app.evaluation.spans import find_spans, normalize_with_offsets


def test_normalize_collapses_whitespace_and_lowercases():
    normalized, _ = normalize_with_offsets("  Governing\n\n  LAW\t")

    assert normalized == "governing law"


def test_offsets_point_back_into_original_text():
    text = "A  B\nC"
    normalized, offsets = normalize_with_offsets(text)

    assert normalized == "a b c"
    assert [text[i] for i in offsets] == ["A", " ", "B", "\n", "C"]


def test_normalize_applies_nfkc():
    # The "ﬁ" ligature PDFs often contain becomes two letters, both from the same character.
    normalized, offsets = normalize_with_offsets("ﬁle")

    assert normalized == "file"
    assert offsets == [0, 0, 1, 2]


def test_find_spans_matches_across_line_breaks_and_case():
    text = "Intro. This Agreement shall be governed\n  by the laws of Delaware. End."

    [(start, end)] = find_spans(text, "shall be governed by the LAWS of Delaware")

    assert text[start:end] == "shall be governed\n  by the laws of Delaware"


def test_find_spans_returns_every_occurrence():
    text = "Notice. Later: notice again."

    assert find_spans(text, "NOTICE") == [(0, 6), (15, 21)]


def test_find_spans_missing_or_blank_passage_gives_no_spans():
    assert find_spans("Some contract text.", "indemnification") == []
    assert find_spans("Some contract text.", "   ") == []
