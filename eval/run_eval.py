"""RAGAS evaluation of the RBI Regulatory RAG Agent, judged by Claude Haiku 5.5, on a hard budget.

Two separate steps, so answering and judging never mix:
  1. python eval/answer_golden.py --run <run> --sample ...   the RAG system answers; saves eval/results/<run>/
  2. python eval/run_eval.py --run <run> --sample            this script: Claude Haiku 5.5 judges those answers

Metrics (industry standard, RAGAS 0.4):
  faithfulness         are the answer's claims supported by the retrieved passages? (hallucination check)
  factual_correctness  do the answer's claims match the reference answer?
  answer_relevancy     does the answer address the question?
  context_precision    are the retrieved passages relevant (and the relevant ones ranked first)?
  context_recall       do the retrieved passages contain what the reference answer needs?
plus deterministic retrieval (doc hit, page hit, MRR) and system metrics from the answering run
(answer/refusal/error rate, latency p50/p95, LLM calls, tokens, cost per query).
Generation metrics are scored on grounded answers only; refusals count in the refusal rate.

Spend protection (Anthropic credit):
  - hard cap: stops before the judge's spend exceeds --budget (default $1.00)
  - disk cache (eval/results/.judge_cache): a rerun never pays twice for the same judgement
  - resume: judged questions are saved one by one to judged.jsonl and skipped on rerun
  - Haiku 5.5 with thinking disabled at low effort (thinking tokens are billed as output)

    python eval/run_eval.py --sample                               # run golden_full (Groq answers), its sample
    python eval/run_eval.py --run haiku_100 --sample --budget 0.60 # fresh Haiku run, 100 questions (~$0.45)
    python eval/run_eval.py --run haiku_100 --sample --fc-mode recall   # factual correctness as recall
    python eval/run_eval.py --run haiku_100 --sample --langsmith   # also log as a LangSmith experiment
"""
import argparse
import asyncio
import json
import os
import statistics
import sys
import warnings
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

CACHE_DIR = PROJECT_ROOT / "eval" / "results" / ".judge_cache"

JUDGE_MODEL = "claude-haiku-5-5"
JUDGE_PRICE_PER_1M = (0.10, 0.50)  # USD input / output, Anthropic first-party rate (prompts up to 100K tokens)
GENERATION_METRICS = ("faithfulness", "factual_correctness", "answer_relevancy")
CONTEXT_METRICS = ("context_precision", "context_recall")
LANGSMITH_DATASET = "rbi-golden-qa-full"


class BudgetExceeded(RuntimeError):
    pass


class Spend:
    """Tracks the judge's real token usage (from each API response) and enforces the budget."""

    def __init__(self, budget_usd: float):
        self.budget, self.input_tokens, self.output_tokens, self.calls = budget_usd, 0, 0, 0

    @property
    def usd(self) -> float:
        return (self.input_tokens * JUDGE_PRICE_PER_1M[0] + self.output_tokens * JUDGE_PRICE_PER_1M[1]) / 1_000_000

    def check(self) -> None:
        if self.usd >= self.budget:
            raise BudgetExceeded(f"judge spend ${self.usd:.4f} reached the ${self.budget:.2f} budget")


def build_judge(spend: Spend, fc_mode: str = "f1") -> dict:
    """RAGAS metrics with Claude Haiku 5.5 as judge, every API call metered against the budget."""
    import anthropic
    from ragas.cache import DiskCacheBackend
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy, ContextPrecisionWithReference, ContextRecall, FactualCorrectness, Faithfulness,
    )
    from rbi_regulatory_rag_agent.config import EMBEDDING_MODEL_NAME

    client = anthropic.AsyncAnthropic(max_retries=4)
    create = client.messages.create

    async def metered_create(*args, **kwargs):
        spend.check()  # refuse to start a call once the budget is used up
        response = await create(*args, **kwargs)
        spend.input_tokens += response.usage.input_tokens
        spend.output_tokens += response.usage.output_tokens
        spend.calls += 1
        return response

    client.messages.create = metered_create
    # Forced tool use (how RAGAS gets structured output) needs thinking off; Haiku 5.5 allows that at low effort.
    llm = llm_factory(JUDGE_MODEL, provider="anthropic", client=client, max_tokens=2048,
                      thinking={"type": "disabled"}, output_config={"effort": "low"},
                      cache=DiskCacheBackend(cache_dir=str(CACHE_DIR)))
    embeddings = HuggingFaceEmbeddings(model=EMBEDDING_MODEL_NAME)  # local, free
    return {
        "faithfulness": Faithfulness(llm=llm),
        "factual_correctness": FactualCorrectness(llm=llm, mode=fc_mode),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }


async def judge_row(metrics: dict, row: dict, semaphore: asyncio.Semaphore) -> dict:
    q, ref, ans = row["question"], row["reference"], row["answer"]
    ctx = [c["text"] for c in row["contexts"]] or ["(no passages retrieved)"]
    jobs = {
        "context_precision": lambda: metrics["context_precision"].ascore(user_input=q, reference=ref, retrieved_contexts=ctx),
        "context_recall": lambda: metrics["context_recall"].ascore(user_input=q, retrieved_contexts=ctx, reference=ref),
    }
    if row["grounded"]:
        jobs |= {
            "faithfulness": lambda: metrics["faithfulness"].ascore(user_input=q, response=ans, retrieved_contexts=ctx),
            "factual_correctness": lambda: metrics["factual_correctness"].ascore(response=ans, reference=ref),
            "answer_relevancy": lambda: metrics["answer_relevancy"].ascore(user_input=q, response=ans),
        }

    async def run(name, job):
        async with semaphore:
            try:
                return name, float((await job()).value)
            except BudgetExceeded:
                raise
            except Exception as exc:  # one failed metric must not sink the run; it is reported as missing
                print(f"    judge error on {name}: {type(exc).__name__}: {str(exc)[:150]}")
                return name, None

    return dict(await asyncio.gather(*(run(n, j) for n, j in jobs.items())))


def retrieval(row: dict) -> dict:
    ctx, f, p = row["contexts"], row["expected_file"], row["expected_page"]
    rank = next((i for i, c in enumerate(ctx, 1) if c["source_file"] == f and c["page_start"] <= p <= c["page_end"]), None)
    return {"doc_hit": float(any(c["source_file"] == f for c in ctx)), "page_hit": float(rank is not None),
            "reciprocal_rank": 1.0 / rank if rank else 0.0}


def _vals(rows, key):
    return [r[key] for r in rows if r.get(key) is not None and not pd.isna(r[key])]


def _mean(rows, key):
    v = _vals(rows, key)
    return round(statistics.mean(v), 4) if v else None


def _pct(rows, key, q):
    v = sorted(_vals(rows, key))
    return round(v[min(len(v) - 1, int(round(q * (len(v) - 1))))], 4) if v else None


def summarise(rows: list[dict], spend: Spend) -> dict:
    n = len(rows)
    grounded = [r for r in rows if r["grounded"]]
    costs = _vals(rows, "cost_usd")
    return {
        "questions": n,
        "ragas_generation_on_answered": {m: _mean(grounded, m) for m in GENERATION_METRICS},
        "ragas_context": {m: _mean(rows, m) for m in CONTEXT_METRICS},
        "judge_coverage": {m: f"{len(_vals(grounded if m in GENERATION_METRICS else rows, m))}/"
                              f"{len(grounded) if m in GENERATION_METRICS else n}"
                           for m in (*GENERATION_METRICS, *CONTEXT_METRICS)},
        "retrieval": {"doc_hit_rate": _mean(rows, "doc_hit"), "page_hit_rate": _mean(rows, "page_hit"),
                      "mrr": _mean(rows, "reciprocal_rank")},
        "guardrails": {"answer_rate": round(len(grounded) / n, 4) if n else None,
                       "refusal_rate": round(sum(not r["grounded"] and not r.get("error") for r in rows) / n, 4) if n else None,
                       "error_rate": round(sum(bool(r.get("error")) for r in rows) / n, 4) if n else None},
        "system": {"latency_p50_s": _pct(rows, "latency_s", 0.5), "latency_p95_s": _pct(rows, "latency_s", 0.95),
                   "llm_calls_mean": _mean(rows, "llm_calls"), "tokens_mean": _mean(rows, "tokens_total"),
                   "answer_cost_per_query_usd": round(statistics.mean(costs), 7) if costs else None,
                   "answer_cost_per_1000_queries_usd": round(statistics.mean(costs) * 1000, 4) if costs else None,
                   "answered_by": pd.Series([r.get("answered_by") for r in rows]).value_counts().to_dict(),
                   "models": pd.Series([str(r.get("model")) for r in rows]).value_counts().to_dict()},
        "judge": {"model": JUDGE_MODEL, "api_calls_this_run": spend.calls,
                  "input_tokens_this_run": spend.input_tokens, "output_tokens_this_run": spend.output_tokens,
                  "cost_usd_this_run": round(spend.usd, 5)},
    }


def log_to_langsmith(rows: list[dict], run: str) -> None:
    """Log the already-judged results as a LangSmith experiment (no re-answering, no extra judge calls)."""
    from langsmith import Client
    from langsmith.evaluation import evaluate

    client = Client()
    if not client.has_dataset(dataset_name=LANGSMITH_DATASET):
        client.create_dataset(dataset_name=LANGSMITH_DATASET, description="RBI golden Q&A, 240 questions")
    existing = {e.inputs["question"]: e for e in client.list_examples(dataset_name=LANGSMITH_DATASET)}
    missing = [r for r in rows if r["question"] not in existing]
    if missing:
        client.create_examples(dataset_name=LANGSMITH_DATASET, examples=[
            {"inputs": {"question": r["question"]},
             "outputs": {"reference": r["reference"], "document": r["expected_file"], "page": r["expected_page"]}}
            for r in missing])
        existing = {e.inputs["question"]: e for e in client.list_examples(dataset_name=LANGSMITH_DATASET)}
    by_q = {r["question"]: r for r in rows}
    keys = ("doc_hit", "page_hit", "reciprocal_rank", "latency_s", "llm_calls", "cost_usd", *GENERATION_METRICS, *CONTEXT_METRICS)

    def target(inputs):
        r = by_q[inputs["question"]]
        return {"answer": r["answer"], "model": r.get("model"), "answered_by": r.get("answered_by")}

    def scores(run, example):
        r = by_q[example.inputs["question"]]
        out = [{"key": k, "score": float(r[k])} for k in keys if r.get(k) is not None and not pd.isna(r[k])]
        return {"results": out + [{"key": "grounded", "score": float(r["grounded"])}]}

    evaluate(target, data=[existing[q] for q in by_q], evaluators=[scores], experiment_prefix=f"ragas-{run}", max_concurrency=4)


def main() -> None:
    parser = argparse.ArgumentParser(description="RAGAS evaluation with a Claude Haiku 5.5 judge, on a hard budget.")
    parser.add_argument("--run", default="golden_full", help="Results folder under eval/results/ (default golden_full).")
    parser.add_argument("--sample", action="store_true", help="Only the run's random sample (review_sample.json).")
    parser.add_argument("--fc-mode", choices=("f1", "recall", "precision"), default="f1",
                        help="Factual correctness mode (default f1, the RAGAS default).")
    parser.add_argument("--budget", type=float, default=1.00, help="Hard cap on judge spend in USD (default 1.00).")
    parser.add_argument("--concurrency", type=int, default=3, help="Parallel judge calls.")
    parser.add_argument("--langsmith", action="store_true", help="Also log results as a LangSmith experiment.")
    args = parser.parse_args()

    global OUT_DIR, ANSWERS, JUDGED, REVIEW_SAMPLE
    OUT_DIR = PROJECT_ROOT / "eval" / "results" / args.run
    ANSWERS, JUDGED, REVIEW_SAMPLE = OUT_DIR / "answers.jsonl", OUT_DIR / "judged.jsonl", OUT_DIR / "review_sample.json"
    if not os.getenv("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set in .env")
    if not ANSWERS.exists():
        sys.exit(f"No answers in {OUT_DIR}. Run eval/answer_golden.py --run {args.run} first.")

    answers = [json.loads(l) for l in ANSWERS.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.sample:
        sample = set(json.loads(REVIEW_SAMPLE.read_text(encoding="utf-8"))["ids"])
        answers = [r for r in answers if r["id"] in sample]
    judged = {json.loads(l)["id"]: json.loads(l) for l in JUDGED.read_text(encoding="utf-8").splitlines() if l.strip()} \
        if JUDGED.exists() else {}
    pending = [r for r in answers if r["id"] not in judged]
    print(f"Run: {args.run} | judge: {JUDGE_MODEL} | factual_correctness mode: {args.fc_mode}")
    print(f"Answers in scope: {len(answers)} | already judged: {len(answers) - len(pending)} | to judge: {len(pending)} "
          f"| budget ${args.budget:.2f}")

    spend = Spend(args.budget)
    if pending:
        metrics = build_judge(spend, args.fc_mode)
        semaphore = asyncio.Semaphore(args.concurrency)

        async def judge_all():
            for i, row in enumerate(pending, 1):
                try:
                    scores = await judge_row(metrics, row, semaphore)
                except BudgetExceeded as exc:
                    print(f"\nStopped: {exc}. Judged rows are saved; rerun with a higher --budget to continue.")
                    return
                record = {k: v for k, v in row.items() if k not in ("contexts", "usage")}
                record |= retrieval(row) | scores
                with JUDGED.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                judged[row["id"]] = record
                shown = ", ".join(f"{k}={v:.2f}" for k, v in scores.items() if v is not None)
                print(f"[{i}/{len(pending)}] id={row['id']:>4} ${spend.usd:.4f} spent | {shown}")

        asyncio.run(judge_all())

    rows = [judged[r["id"]] for r in answers if r["id"] in judged]
    if not rows:
        sys.exit("Nothing judged yet.")
    summary = summarise(rows, spend)
    pd.DataFrame(rows).to_csv(OUT_DIR / "ragas_scores.csv", index=False, encoding="utf-8")
    (OUT_DIR / "ragas_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved: {OUT_DIR / 'ragas_scores.csv'} and ragas_summary.json")
    if args.langsmith:
        log_to_langsmith(rows, args.run)


if __name__ == "__main__":
    main()
