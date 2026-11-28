# chunker/evaluate.py
"""Chunking-quality metric, independent of retrieval/generation: does any
chunking strategy ever cut a clause in half?

Ground truth comes from structure_aware.py's own clause-boundary detection
(the document's numbering is the source of truth, regardless of which
strategy is being scored). Each strategy then reports its own chunk
char-spans, and clause_integrity_rate checks whether every clause landed
fully inside a single chunk."""
from pathlib import Path

from rbi_regulatory_rag_agent.core.ingest import PageRecorder
from rbi_regulatory_rag_agent.core.chunker.common import group_by_document, build_offset_map
from rbi_regulatory_rag_agent.core.chunker import structure_aware, llamaindex_recursive
from llama_index.core import Document


def get_gold_clauses(full_text: str) -> list[tuple[int, int]]:
    """Ground truth: every atomic clause's (char_start, char_end) span, straight from the
    document's own numbering — independent of any chunking strategy."""
    boundaries = structure_aware._find_clause_boundaries(full_text)
    units = structure_aware._build_atomic_units(full_text, boundaries)
    return [(char_start, char_end) for _, char_start, char_end, _ in units]


def get_structure_aware_chunk_spans(full_text: str) -> list[tuple[int, int]]:
    """Replays structure_aware's own logic, but returns char spans instead of page numbers."""
    boundaries = structure_aware._find_clause_boundaries(full_text)
    units = structure_aware._build_atomic_units(full_text, boundaries)
    groups = structure_aware._merge_units(units)

    spans = []
    for group_text, char_start, char_end, _ in groups:
        body = group_text.strip()
        if not body:
            continue
        if len(body) <= structure_aware.BODY_BUDGET:
            spans.append((char_start, char_end))
        else:
            spans.extend(
                (abs_start, abs_end)
                for _, abs_start, abs_end in structure_aware._split_fixed(
                    body, char_start, structure_aware.BODY_BUDGET, structure_aware.CHUNK_OVERLAP
                )
            )
    return spans


def get_llamaindex_chunk_spans(full_text: str) -> list[tuple[int, int]]:
    """Same idea, for the LlamaIndex strategy — its nodes already carry char offsets."""
    nodes = llamaindex_recursive.SPLITTER.get_nodes_from_documents([Document(text=full_text)])
    return [(n.start_char_idx, n.end_char_idx) for n in nodes if n.text.strip()]


def clause_integrity_rate(gold_clauses: list[tuple[int, int]], chunk_spans: list[tuple[int, int]]) -> dict:
    """For each gold clause, checks whether some single chunk fully contains it.
    Returns counts plus the rate — 1.0 means no clause was ever split across chunks."""
    split_clauses = []
    for clause_start, clause_end in gold_clauses:
        intact = any(chunk_start <= clause_start and clause_end <= chunk_end for chunk_start, chunk_end in chunk_spans)
        if not intact:
            split_clauses.append((clause_start, clause_end))

    total = len(gold_clauses)
    split = len(split_clauses)
    return {
        "total_clauses": total,
        "intact": total - split,
        "split": split,
        "integrity_rate": (total - split) / total if total else 1.0,
        "split_clause_spans": split_clauses,
    }


# Register every chunking strategy here as it's added — this is the single
# place evaluate_chunking_strategies() reads from.
CHUNKING_STRATEGIES = {
    "structure_aware": get_structure_aware_chunk_spans,
    "llamaindex_recursive": get_llamaindex_chunk_spans,
}


def evaluate_chunking_strategies(records: list[PageRecorder]) -> None:
    """Runs clause_integrity_rate for every registered strategy, across the whole corpus, and prints a comparison."""
    grouped = group_by_document(records)
    totals = {name: {"total": 0, "intact": 0, "split": 0} for name in CHUNKING_STRATEGIES}

    for (_doc_id, _source_file), pages in grouped.items():
        pages = sorted(pages, key=lambda r: r.page_number)
        full_text, _ = build_offset_map(pages)
        gold_clauses = get_gold_clauses(full_text)

        for name, span_fn in CHUNKING_STRATEGIES.items():
            chunk_spans = span_fn(full_text)
            result = clause_integrity_rate(gold_clauses, chunk_spans)
            totals[name]["total"] += result["total_clauses"]
            totals[name]["intact"] += result["intact"]
            totals[name]["split"] += result["split"]

    print("\nChunking strategy comparison (Clause Integrity Rate):")
    for name, t in totals.items():
        rate = t["intact"] / t["total"] if t["total"] else 1.0
        print(f"  {name:22s} total_clauses={t['total']:5d}  intact={t['intact']:5d}  split={t['split']:5d}  integrity_rate={rate:.2%}")


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    from rbi_regulatory_rag_agent.config import DATA_FOLDER, CACHE_PATH
    from rbi_regulatory_rag_agent.core.ingest import ingest_corpus

    records = ingest_corpus(DATA_FOLDER, CACHE_PATH)
    evaluate_chunking_strategies(records)
