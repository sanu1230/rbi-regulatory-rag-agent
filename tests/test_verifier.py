from rbi_regulatory_rag_agent.core.llm_provider import GeneratedAnswer
from rbi_regulatory_rag_agent.core.retriever import RetrievedChunk
from rbi_regulatory_rag_agent.core.verifier import extract_citations, verify_citations

CHUNKS = [RetrievedChunk("c1", "d1", "text", "KYC.pdf", 3, 4, 0.9)]


def make_answer(text):
    return GeneratedAnswer("q", text, ["c1"], "test-model")


def test_extract_citations_parses_tags():
    text = "Rule A [KYC.pdf p.3-4]. Rule B [Lending Directions.pdf p.10-12]."
    assert extract_citations(text) == [("KYC.pdf", 3, 4), ("Lending Directions.pdf", 10, 12)]


def test_valid_citation_is_grounded():
    result = verify_citations(make_answer("Claim [KYC.pdf p.3-4]"), CHUNKS)
    assert result.is_grounded
    assert result.invalid_citations == []


def test_wrong_page_is_not_grounded():
    result = verify_citations(make_answer("Claim [KYC.pdf p.9-9]"), CHUNKS)
    assert not result.is_grounded
    assert result.invalid_citations == ["[KYC.pdf p.9-9]"]


def test_missing_citation_is_not_grounded():
    result = verify_citations(make_answer("Claim with no source"), CHUNKS)
    assert not result.is_grounded
    assert result.invalid_citations == ["[MISSING_CITATION]"]

LONG = "Reserve Bank of India (Non-Banking Financial Companies – Know Your Customer) Directions, 2025 (Updated as on December 29, 2025).pdf"
NBFC = [RetrievedChunk("n1", "d2", "text", LONG, 40, 41, 0.9), RetrievedChunk("k1", "d1", "text", "01_KYC_Master_Direction_2016.pdf", 39, 40, 0.9)]


def test_fullwidth_brackets_are_accepted_and_normalised():
    result = verify_citations(make_answer("2 years【01_KYC_Master_Direction_2016.pdf p.39-40】."), NBFC)
    assert result.is_grounded
    assert result.normalized_answer == "2 years[01_KYC_Master_Direction_2016.pdf p.39-40]."


def test_unicode_hyphen_and_missing_comma_still_match_real_file():
    typed = "Reserve Bank of India (Non‑Banking Financial Companies – Know Your Customer) Directions, 2025 (Updated as on December 29 2025).pdf"
    result = verify_citations(make_answer(f"Rule [{typed} p.40-41]"), NBFC)
    assert result.is_grounded
    assert result.citations == [(LONG, 40, 41)]
    assert LONG in result.normalized_answer


def test_page_inside_retrieved_chunk_range_is_valid():
    assert verify_citations(make_answer(f"Rule [{LONG} p.41-41]"), NBFC).is_grounded


def test_page_outside_any_chunk_is_still_invalid():
    result = verify_citations(make_answer(f"Rule [{LONG} p.42-44]"), NBFC)
    assert not result.is_grounded and result.invalid_citations == [f"[{LONG} p.42-44]"]


def test_one_bad_citation_fails_the_whole_answer():
    text = "A [01_KYC_Master_Direction_2016.pdf p.39-40]. B [Made_Up.pdf p.1-1]."
    assert not verify_citations(make_answer(text), NBFC).is_grounded


def test_source_id_is_resolved_to_file_and_pages():
    sid = NBFC[1].source_id
    result = verify_citations(make_answer(f"2 years [{sid}]."), NBFC)
    assert result.is_grounded
    assert result.citations == [("01_KYC_Master_Direction_2016.pdf", 39, 40)]
    assert result.normalized_answer == "2 years [01_KYC_Master_Direction_2016.pdf p.39-40]."


def test_several_ids_in_one_bracket():
    a, b = NBFC[0].source_id, NBFC[1].source_id
    result = verify_citations(make_answer(f"Both say so [{a}, {b}]."), NBFC)
    assert result.is_grounded and len(result.citations) == 2


def test_unknown_source_id_is_invalid():
    result = verify_citations(make_answer("Claim [S-00000]."), NBFC)
    assert not result.is_grounded and result.invalid_citations == ["[S-00000]"]


def test_source_ids_are_stable_and_distinct():
    assert NBFC[0].source_id == RetrievedChunk("n1", "x", "y", "z", 1, 1, 0.0).source_id
    assert NBFC[0].source_id != NBFC[1].source_id
