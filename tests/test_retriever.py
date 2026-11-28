"""Hybrid retrieval tests on the in-memory Chroma fixture: no downloads, no API."""
from rbi_regulatory_rag_agent.core.retriever import RetrievedChunk, reciprocal_rank_fusion, search, tokenize


def chunk(cid):
    return RetrievedChunk(cid, "d", "t", "f.pdf", 1, 1, 0.0)


def test_tokenize_keeps_identifiers_whole_and_split():
    tokens = tokenize("Circular DOR.RRC.REC.302/33-01-010 on Repeal")
    assert "dor.rrc.rec.302/33-01-010" in tokens and "rec" in tokens and "302" in tokens
    assert "repeal" in tokens and "on" not in tokens


def test_rrf_rewards_chunks_found_by_both_retrievers():
    fused = reciprocal_rank_fusion([[chunk("a"), chunk("b")], [chunk("b"), chunk("c")]])
    assert [c.chunk_id for c in fused][0] == "b"
    assert fused[0].score > fused[1].score


def test_hybrid_finds_exact_keyword_that_dense_ranks_low(collection, embedder):
    # FakeEmbedder always points at the KYC direction, so dense ranks Lending last;
    # BM25 matches the exact word "APR" and lifts it into the top 2.
    dense = search("APR", collection, embedder, top_k=2, mode="dense")
    hybrid = search("APR", collection, embedder, top_k=2, mode="hybrid")
    assert "l1" not in [c.chunk_id for c in dense]
    assert "l1" in [c.chunk_id for c in hybrid]


def test_hybrid_respects_source_file_filter(collection, embedder):
    results = search("KYC documents", collection, embedder, top_k=5, where={"source_file": "Lending.pdf"})
    assert {c.source_file for c in results} == {"Lending.pdf"}
