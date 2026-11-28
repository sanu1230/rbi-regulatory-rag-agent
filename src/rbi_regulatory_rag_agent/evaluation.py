"""Retrieval evaluation on the golden set: no LLM, free, deterministic, repeatable.

Runs each golden question through the retriever and checks whether the expected document/page came back:
    doc hit rate, page hit rate, MRR (mean reciprocal rank of the expected page)

    python -m rbi_regulatory_rag_agent.evaluation                         # 50-question set
    python -m rbi_regulatory_rag_agent.evaluation --dataset full          # 240 questions
    python -m rbi_regulatory_rag_agent.evaluation --dataset full --retrieval-mode dense

Answer quality (faithfulness, factual correctness, context precision/recall, answer relevancy) is
measured with RAGAS in eval/run_eval.py.
"""
from dataclasses import dataclass
from pathlib import Path

import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer

from rbi_regulatory_rag_agent.core.retriever import search


@dataclass
class EvalCase:
    query: str
    expected_source_file: str
    expected_page: int
    expected_answer: str


@dataclass
class EvalResult:
    query: str
    expected_source_file: str
    expected_page: int
    retrieved_source_files: list[str]
    hit: bool
    page_hit: bool
    rank: int | None
    reciprocal_rank: float


def load_eval_cases(eval_set_path: Path) -> list[EvalCase]:
    """Loads the golden Q&A set from the eval Excel file."""
    df = pd.read_excel(eval_set_path)
    required_columns = ("question", "document", "page", "answer")
    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        raise ValueError(f"Evaluation set is missing required columns: {sorted(missing_columns)}")
    if df.empty:
        raise ValueError("Evaluation set contains no cases.")

    for column in required_columns:
        if df[column].isna().any():
            raise ValueError(f"Evaluation set contains blank values in {column!r}.")

    cases = []
    for _, row in df.iterrows():
        query = str(row["question"]).strip()
        source_file = str(row["document"]).strip()
        answer = str(row["answer"]).strip()
        page_value = float(row["page"])
        if not query or not source_file or not answer:
            raise ValueError("Evaluation set contains empty text fields after trimming whitespace.")
        if not page_value.is_integer() or page_value < 1:
            raise ValueError(f"Evaluation page must be a positive integer, got {row['page']!r}.")
        cases.append(EvalCase(query, source_file, int(page_value), answer))
    return cases


def evaluate_case(case: EvalCase, collection: chromadb.Collection, model: SentenceTransformer, top_k: int,
                  retrieval_mode: str | None = None) -> EvalResult:
    """Runs retrieval for one eval case and checks if the expected source file/page was retrieved."""
    kwargs = {"mode": retrieval_mode} if retrieval_mode else {}
    retrieved = search(case.query, collection, model, top_k, **kwargs)
    retrieved_source_files = [chunk.source_file for chunk in retrieved]

    rank = None
    for i, chunk in enumerate(retrieved, start=1):
        if chunk.source_file == case.expected_source_file and chunk.page_start <= case.expected_page <= chunk.page_end:
            rank = i
            break

    return EvalResult(
        query=case.query,
        expected_source_file=case.expected_source_file,
        expected_page=case.expected_page,
        retrieved_source_files=retrieved_source_files,
        hit=case.expected_source_file in retrieved_source_files,
        page_hit=rank is not None,
        rank=rank,
        reciprocal_rank=1 / rank if rank else 0.0,
    )


def validate_results(results: list[EvalResult]) -> None:
    """Sanity-checks the eval results before scoring."""
    if not results:
        raise ValueError("No eval results to validate.")


def evaluate_corpus(eval_cases: list[EvalCase], collection: chromadb.Collection, model: SentenceTransformer,
                    top_k: int = 5, retrieval_mode: str | None = None) -> list[EvalResult]:
    """Runs every eval case through retrieval and returns the results."""
    results = [evaluate_case(case, collection, model, top_k, retrieval_mode) for case in eval_cases]
    validate_results(results)
    return results


def hit_rate(results: list[EvalResult]) -> float:
    """Fraction of eval cases where the expected source file was retrieved (document-level, ignores page)."""
    return sum(r.hit for r in results) / len(results)


def page_hit_rate(results: list[EvalResult]) -> float:
    """Fraction of eval cases where the expected page (within the expected document) was retrieved."""
    return sum(r.page_hit for r in results) / len(results)


def mean_reciprocal_rank(results: list[EvalResult]) -> float:
    """Mean reciprocal rank of the first chunk matching the expected document+page (0 if never found)."""
    return sum(r.reciprocal_rank for r in results) / len(results)


if __name__ == "__main__":
    import argparse
    import sys
    sys.stdout.reconfigure(encoding="utf-8")

    from rbi_regulatory_rag_agent.config import (
        VECTOR_STORE_PATH, VECTOR_COLLECTION_NAME, EMBEDDING_MODEL_NAME, EVAL_SET_PATH, EVAL_SET_FULL_PATH,
    )
    from rbi_regulatory_rag_agent.core.embedder import load_model

    parser = argparse.ArgumentParser(description="Retrieval evaluation on the golden set (no LLM).")
    parser.add_argument("--dataset", choices=("small", "full"), default="small", help="small = 50 Q, full = 240 Q")
    parser.add_argument("--retrieval-mode", choices=("hybrid", "dense"), default=None,
                        help="Default: config.RETRIEVAL_MODE")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--quiet", action="store_true", help="Only print the summary.")
    args = parser.parse_args()

    client = chromadb.PersistentClient(path=str(VECTOR_STORE_PATH))
    collection = client.get_collection(VECTOR_COLLECTION_NAME)
    model = load_model(EMBEDDING_MODEL_NAME)
    eval_cases = load_eval_cases(EVAL_SET_FULL_PATH if args.dataset == "full" else EVAL_SET_PATH)

    results = evaluate_corpus(eval_cases, collection, model, top_k=args.top_k, retrieval_mode=args.retrieval_mode)
    if not args.quiet:
        for r in results:
            status = "HIT" if r.hit else "MISS"
            page_status = f"PAGE HIT (rank {r.rank})" if r.page_hit else "PAGE MISS"
            print(f"[{status} | {page_status}] {r.query} -> expected {r.expected_source_file} p.{r.expected_page}, got {r.retrieved_source_files}")

    print(f"\nDataset: {args.dataset} ({len(results)} questions) | retrieval mode: "
          f"{args.retrieval_mode or 'config default'} | top_k={args.top_k}")
    print(f"Hit rate (document-level): {hit_rate(results):.2%}")
    print(f"Page hit rate: {page_hit_rate(results):.2%}")
    print(f"Mean reciprocal rank (document+page): {mean_reciprocal_rank(results):.3f}")
