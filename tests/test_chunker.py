"""Structure-aware chunker: clause boundaries, guards, merging, and the natural-break fallback for
clauses longer than the chunk budget. Offline, no PDFs."""
import pytest

from rbi_regulatory_rag_agent.core.chunker import structure_aware as sa
from rbi_regulatory_rag_agent.core.ingest import PageRecorder


def pages(*texts):
    return [PageRecorder(t, "a.pdf", 0.0, i, "d" * 32) for i, t in enumerate(texts, 1)]


@pytest.fixture
def small_budget(monkeypatch):
    """Shrink the budgets so short test texts exercise the oversized-clause fallback."""
    monkeypatch.setattr(sa, "BODY_BUDGET", 200)
    monkeypatch.setattr(sa, "PIECE_BUDGET", 160)
    monkeypatch.setattr(sa, "MIN_PIECE", 40)
    monkeypatch.setattr(sa, "SENTENCE_OVERLAP_MAX", 60)


# ---- boundaries and guards

def test_boundaries_at_line_starts_only():
    text = "1. Scope\nThese Directions apply.\n(a) first item\nas stated in 2. above\n"
    lines = [l for _, _, l in sa._find_clause_boundaries(text) if l]
    assert lines == ["1. Scope", "(a) first item"]


def test_toc_lines_are_not_boundaries():
    text = "Section I Introduction ........ 3\n1. Scope\nbody\n"
    assert all("...." not in l for _, _, l in sa._find_clause_boundaries(text))


def test_wrapped_cross_reference_is_not_a_boundary():
    text = ("(x) 'Digital Signature' shall have the same meaning as assigned to it in clause\n"
            "(p) of sub-section (1) of section 2 of the Act;\n"
            "(y) next definition\n")
    lines = [l for _, _, l in sa._find_clause_boundaries(text) if l]
    assert lines == [text.splitlines()[0], "(y) next definition"]


def test_rule_number_after_wrapped_rule_is_not_a_boundary():
    text = "1. Records shall be maintained, as provided in Rule\n114H.\n2. Next clause\n"
    lines = [l for _, _, l in sa._find_clause_boundaries(text) if l]
    assert "114H." not in lines and "2. Next clause" in lines


def test_lowercase_section_reference_is_not_a_heading():
    assert not sa._is_heading_line("section 31A of the Act")
    assert sa._is_heading_line("CHAPTER IV")


# ---- merging

def test_whole_clauses_are_merged_never_split_when_they_fit():
    text = "1. First clause.\n2. Second clause.\n3. Third clause.\n"
    chunks = sa.split_text(text, [(0, 1)])
    assert len(chunks) == 1 and all(c in chunks[0][0] for c in ("1. First", "2. Second", "3. Third"))


def test_breadcrumb_prefix_and_new_chunk_on_heading_change():
    text = "CHAPTER I\nPRELIMINARY\n1. Short title.\nCHAPTER II\nDEFINITIONS\n2. Terms.\n"
    chunks = [c[0] for c in sa.split_text(text, [(0, 1)])]
    assert any(c.startswith("CHAPTER I PRELIMINARY:") and "1. Short title" in c for c in chunks)
    assert any(c.startswith("CHAPTER II DEFINITIONS:") and "2. Terms" in c for c in chunks)


# ---- fallback for one clause longer than the budget

LONG_CLAUSE = ("5.12 The regulated entity shall verify the customer. It shall record the details in the "
               "register. Rs. 50,000 is the limit for small accounts. The account shall be reviewed every "
               "year. No. 3 of the schedule applies to such accounts. Periodic updation is required for "
               "high risk customers. Low risk customers need updation once in ten years.")


def test_oversized_clause_is_cut_at_sentence_ends(small_budget):
    pieces = sa._split_oversized(LONG_CLAUSE, 0)
    assert len(pieces) > 1
    for text, _, _ in pieces:
        assert text.rstrip().endswith(".")


def test_no_cut_after_abbreviations(small_budget):
    pieces = sa._split_oversized(LONG_CLAUSE, 0)
    for text, _, _ in pieces:
        body = text.split("(continued): ", 1)[-1]
        assert not body.startswith(("50,000", "3 of the schedule"))
        assert not text.rstrip().endswith(("Rs.", "No."))


def test_continuation_pieces_carry_the_clause_number(small_budget):
    pieces = sa._split_oversized(LONG_CLAUSE, 0)
    assert not pieces[0][0].startswith("5.12 (continued)")
    assert all(p[0].startswith("5.12 (continued): ") for p in pieces[1:])


def test_previous_sentence_is_carried_as_overlap(small_budget):
    pieces = sa._split_oversized(LONG_CLAUSE, 0)
    first_last_sentence = pieces[0][0].rstrip().rsplit(". ", 1)[-1]
    assert first_last_sentence in pieces[1][0]


def test_line_end_preferred_over_sentence_end(small_budget):
    text = ("7.1 First paragraph has one sentence. And another one here.\n"
            "Second paragraph starts on its own line and runs on for a while with more words; "
            "it keeps going so the clause is long enough to need a cut somewhere sensible.")
    pieces = sa._split_oversized(text, 0)
    assert pieces[0][0].endswith("another one here.")


def test_single_sentence_longer_than_budget_falls_back_to_words(small_budget):
    text = "9.9 " + " ".join(["word"] * 120)
    pieces = sa._split_oversized(text, 0)
    assert len(pieces) > 1 and all(len(p[0]) <= sa.PIECE_BUDGET + sa.LABEL_RESERVE for p in pieces)
    assert all(not p[0].endswith("wor") for p in pieces)


def test_pieces_keep_exact_offsets_for_page_mapping(small_budget):
    base = 1000
    for text, start, end in sa._split_oversized(LONG_CLAUSE, base):
        body = text.split("(continued): ", 1)[-1]
        assert LONG_CLAUSE[start - base:end - base].strip() == body


def test_long_clause_across_pages_gets_correct_page_range(small_budget):
    recs = pages("5.12 The regulated entity shall verify the customer. It shall record the details in the "
                 "register. Rs. 50,000 is the limit for small accounts.",
                 "The account shall be reviewed every year. Periodic updation is required for high risk "
                 "customers. Low risk customers need updation once in ten years.")
    chunks = sa.chunk_document(recs, __import__("pathlib").Path("a.pdf"))
    assert chunks[0].page_start == 1 and chunks[-1].page_end == 2
    assert all(c.page_start <= c.page_end for c in chunks)


def test_chunk_cache_invalid_when_chunker_version_changes(tmp_path):
    from rbi_regulatory_rag_agent.core.chunker import common
    folder = tmp_path / "corpus"
    folder.mkdir()
    (folder / "a.pdf").write_bytes(b"x")
    import hashlib
    doc_id = hashlib.md5(b"x").hexdigest()
    key = hashlib.sha256(b"a.pdf").hexdigest()[:8]
    chunks = [common.Chunk(f"{doc_id}:{key}:0000", "text", "a.pdf", doc_id, 1, 1)]
    cache = tmp_path / "chunks.json"
    common.save_cache(chunks, cache, "1")
    assert common.chunk_cache_is_valid(chunks, folder, cache, "1")
    assert not common.chunk_cache_is_valid(chunks, folder, cache, "2")


def test_real_budget_no_chunk_exceeds_max_size():
    text = "4.4 " + "This sentence is part of a very long clause. " * 200
    chunks = sa.split_text(text, [(0, 1)])
    assert len(chunks) > 1 and all(len(c[0]) <= sa.MAX_CHUNK_SIZE for c in chunks)
