"""Answer golden-set questions through the real service, one question at a time, resumably.

Each evaluation run lives in its own folder, eval/results/<run>/, so runs never mix:
  answers.jsonl        one line per answered question (answer, path, model, tokens, cost, latency, passages)
  review_sample.json   the random question sample for this run (drawn once with --seed, then reused)

The model can be chosen per run without editing config.py:
  --provider groq|gemini|anthropic  --model <model id>  --no-fallback (only that model may answer)

Safety:
  - every answer is saved immediately; rerunning skips questions already answered (resume)
  - --budget stops answering before the run's answering cost exceeds the cap (USD)
  - Groq free tier: pauses between questions to stay under 8K tokens/min, waits out per-minute limits,
    stops cleanly on the daily limit
  - a rate/quota limit stops the run; any other failure is recorded as an error (counted in error_rate)

Examples:
    # Original Groq run (30-question sample, folder golden_full)
    python eval/answer_golden.py --sample

    # Fresh run: 100 random questions answered by Claude Haiku 5.5 only, capped at $0.50
    python eval/answer_golden.py --run haiku_100 --sample --size 100 --seed 7 \\
        --provider anthropic --model claude-haiku-5-5 --no-fallback --budget 0.50

    python eval/answer_golden.py --run haiku_100 --sample --size 100 --seed 7 --status   # progress only

Then judge with RAGAS:  python eval/run_eval.py --run <run> --sample
"""
import argparse
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

warnings.filterwarnings("ignore", category=DeprecationWarning)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

TOKENS_PER_MINUTE_BUDGET = 7000  # Groq free tier: stay a little under 8,000 tokens/min


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Answer the golden set resumably.")
    parser.add_argument("--run", default="golden_full", help="Results folder under eval/results/ (default golden_full).")
    parser.add_argument("--sample", action="store_true", help="Restrict to a reproducible random sample.")
    parser.add_argument("--size", type=int, default=30, help="Sample size (default 30).")
    parser.add_argument("--seed", type=int, default=42, help="Sample seed (default 42).")
    parser.add_argument("--provider", choices=("groq", "gemini", "anthropic"), help="Answering provider for this run.")
    parser.add_argument("--model", help="Answering model id for this run, e.g. claude-haiku-5-5.")
    parser.add_argument("--no-fallback", action="store_true", help="Only the chosen model may answer.")
    parser.add_argument("--budget", type=float, help="Stop before this run's answering cost exceeds N USD.")
    parser.add_argument("--max", type=int, help="Answer at most N questions in this run.")
    parser.add_argument("--status", action="store_true", help="Only print progress.")
    return parser.parse_args()


ARGS = parse_args()
# The package reads these at import time, so they are set before it is imported.
if ARGS.provider:
    os.environ["PRIMARY_LLM_PROVIDER"] = ARGS.provider
if ARGS.model:
    os.environ["LLM_MODEL_NAME"] = ARGS.model
if ARGS.no_fallback:
    os.environ["FALLBACK_LLM_PROVIDER"] = "none"
os.environ.setdefault("PRIMARY_LLM_MAX_RETRIES", "6")  # batch job: let the SDK wait out per-minute limits

from langchain_core.callbacks import get_usage_metadata_callback  # noqa: E402

from rbi_regulatory_rag_agent.config import (  # noqa: E402
    EVAL_SET_FULL_PATH, FALLBACK_LLM_PROVIDER, LLM_MODEL_NAME, LLM_PRICES_PER_1M, PRIMARY_LLM_PROVIDER,
)

OUT_DIR = PROJECT_ROOT / "eval" / "results" / ARGS.run
ANSWERS = OUT_DIR / "answers.jsonl"
REVIEW_SAMPLE = OUT_DIR / "review_sample.json"


def load_golden() -> pd.DataFrame:
    df = pd.read_excel(EVAL_SET_FULL_PATH)
    df["id"] = df["id"].astype(str)
    return df


def review_sample(all_ids: list[str], size: int, seed: int) -> list[str]:
    """Fixed random sample of question ids: drawn once with a seed, saved, then reused so it never changes."""
    if REVIEW_SAMPLE.exists():
        saved = json.loads(REVIEW_SAMPLE.read_text(encoding="utf-8"))
        if (saved["size"], saved["seed"]) != (size, seed):
            sys.exit(f"{REVIEW_SAMPLE} was drawn with size={saved['size']} seed={saved['seed']}; "
                     f"use those values or a new --run folder.")
        return saved["ids"]
    ids = random.Random(seed).sample(sorted(all_ids, key=lambda x: (len(x), x)), size)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_SAMPLE.write_text(json.dumps({"seed": seed, "size": size, "ids": ids}, indent=2), encoding="utf-8")
    return ids


def read_answers() -> list[dict]:
    if not ANSWERS.exists():
        return []
    return [json.loads(line) for line in ANSWERS.read_text(encoding="utf-8").splitlines() if line.strip()]


def price(model: str, input_tokens: int, output_tokens: int) -> float | None:
    key = next((k for k in LLM_PRICES_PER_1M if k in model or model in k), None)
    if key is None:
        return None
    p_in, p_out = LLM_PRICES_PER_1M[key]
    return (input_tokens * p_in + output_tokens * p_out) / 1_000_000


def main() -> None:
    golden = load_golden()
    if ARGS.sample:
        sample_ids = review_sample(golden["id"].tolist(), ARGS.size, ARGS.seed)
        golden = golden[golden["id"].isin(sample_ids)]
        print(f"Random sample: {len(golden)} of {len(load_golden())} questions (seed {ARGS.seed})")
    previous = read_answers()
    finished = {r["id"] for r in previous} & set(golden["id"])
    pending = golden[~golden["id"].isin(finished)]
    spent = sum(r.get("cost_usd") or 0 for r in previous if r["id"] in finished)
    print(f"Run: {ARGS.run} | model: {PRIMARY_LLM_PROVIDER}/{LLM_MODEL_NAME} | fallback: {FALLBACK_LLM_PROVIDER}")
    print(f"Questions in scope: {len(golden)} | answered: {len(finished)} | pending: {len(pending)} "
          f"| answering cost so far: ${spent:.4f}" + (f" of ${ARGS.budget:.2f}" if ARGS.budget else ""))
    if ARGS.status or pending.empty:
        return
    if ARGS.max:
        pending = pending.head(ARGS.max)

    from rbi_regulatory_rag_agent.core.llm_provider import BREAKER
    from rbi_regulatory_rag_agent.service import RBIRegulatoryService
    service = RBIRegulatoryService()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pace = PRIMARY_LLM_PROVIDER == "groq"

    for n, row in enumerate(pending.itertuples(index=False), start=1):
        if ARGS.budget is not None and spent >= ARGS.budget:
            print(f"\nStopping: answering cost ${spent:.4f} reached the ${ARGS.budget:.2f} budget.")
            break
        for attempt in range(4):
            with get_usage_metadata_callback() as usage_cb:
                r = service.ask(row.question)
            # Per-MINUTE limit (an agent question can burst past Groq's 8K tokens/min): wait, retry the same question.
            if r.error and "per minute" in r.error.lower() and attempt < 3:
                print(f"    per-minute token limit hit; waiting 65s and retrying question {row.id} ({attempt + 1}/3)")
                BREAKER.reset()  # the failed call opened the circuit; the primary must be tried again
                time.sleep(65)
                continue
            break
        if r.error and any(s in r.error.lower() for s in ("429", "rate limit", "resource_exhausted", "quota")):
            print(f"\nStopping on a rate/quota limit ({r.error[:160]}).")
            print("Rerun later; finished answers are kept and will not be repeated.")
            break

        usage = {m: {"input": u.get("input_tokens", 0), "output": u.get("output_tokens", 0)}
                 for m, u in usage_cb.usage_metadata.items()}
        costs = [price(m, u["input"], u["output"]) for m, u in usage.items()]
        tokens = sum(u["input"] + u["output"] for u in usage.values())
        cost = round(sum(c for c in costs if c is not None), 6) if costs else 0.0
        spent += cost
        record = {
            "id": row.id, "question": row.question, "reference": row.answer,
            "expected_file": row.document, "expected_page": int(row.page),
            "answer": r.answer, "grounded": r.grounded, "answered_by": r.answered_by,
            "escalated": r.fallback_used and r.answered_by == "agent", "model": r.model,
            "llm_calls": r.llm_calls, "tool_calls": len(r.tool_calls), "latency_s": r.latency_ms / 1000,
            "usage": usage, "tokens_total": tokens, "cost_usd": cost,
            "citations": r.citations, "invalid_citations": r.invalid_citations, "contexts": r.contexts,
            "error": r.error,  # a real system failure (counted in error_rate), not a rate limit
        }
        with ANSWERS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        status = "grounded" if r.grounded else ("ERROR" if r.error else "refused")
        print(f"[{len(finished) + n}/{len(golden)}] {status:8} {r.answered_by:14} {r.model or '-':20} "
              f"{r.latency_ms / 1000:5.1f}s {tokens:6d} tok ${cost:.5f} (total ${spent:.4f})  {row.question[:50]}")

        if pace:  # Groq free tier: a question that used T tokens "costs" T/budget minutes of allowance
            time.sleep(max(1.0, tokens / TOKENS_PER_MINUTE_BUDGET * 60))

    done = {r["id"] for r in read_answers()} & set(golden["id"])
    print(f"\nAnswered so far: {len(done)}/{len(golden)} | answering cost: ${spent:.4f}  ->  {ANSWERS}")


if __name__ == "__main__":
    main()
