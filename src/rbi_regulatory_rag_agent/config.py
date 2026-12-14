# config.py
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

DATA_FOLDER = Path(__file__).resolve().parent.parent.parent / "regulatory_corpus"
CACHE_PATH = Path(__file__).resolve().parent.parent.parent / "cache" / "ingest_cache.json"
CHUNKER_STRATEGY = "structure_aware"  # "structure_aware" | "llamaindex_recursive"
CHUNKS_CACHE_PATH = Path(__file__).resolve().parent.parent.parent / "cache" / "chunks_cache_structure_aware.json"
CHUNKS_CACHE_PATH_LLAMAINDEX = Path(__file__).resolve().parent.parent.parent / "cache" / "chunks_cache_llamaindex.json"
EMBEDDINGS_CACHE_PATH = Path(__file__).resolve().parent.parent.parent / "cache" / "embeddings_cache_structure_aware.json"
EMBEDDINGS_CACHE_PATH_LLAMAINDEX = Path(__file__).resolve().parent.parent.parent / "cache" / "embeddings_cache_llamaindex.json"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
RETRIEVAL_MODE = "hybrid"   # "hybrid" (BM25 + dense, fused with RRF) | "dense"
HYBRID_CANDIDATES = 20      # candidates taken from EACH retriever before fusion
RRF_K = 60                  # Reciprocal Rank Fusion constant (60 is the value from the original RRF paper)
VECTOR_STORE_PATH = Path(__file__).resolve().parent.parent.parent / "cache" / "vector_store"
VECTOR_COLLECTION_NAME = "rbi_compliance_chunks"
INDEX_MANIFEST_PATH = Path(__file__).resolve().parent.parent.parent / "cache" / "pipeline_run_manifest.json"
# LLMs. The primary answers; the fallback takes over when the primary fails (5xx, 429, timeout, bad output).
# Providers: "groq" (GROQ_API_KEY) | "gemini" (GEMINI_API_KEY / GOOGLE_API_KEY) | "anthropic" (ANTHROPIC_API_KEY).
# A provider without a key is skipped. Env vars override the defaults for one run (e.g. an evaluation with Claude)
# without editing this file: PRIMARY_LLM_PROVIDER, LLM_MODEL_NAME, FALLBACK_LLM_PROVIDER ("none" disables fallback).
PRIMARY_LLM_PROVIDER = os.getenv("PRIMARY_LLM_PROVIDER", "groq")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "openai/gpt-oss-120b")  # default: $0.15 / $0.60 per 1M tokens
FALLBACK_LLM_PROVIDER = os.getenv("FALLBACK_LLM_PROVIDER", "gemini")
FALLBACK_LLM_MODEL_NAME = os.getenv("FALLBACK_LLM_MODEL_NAME", "gemini-3.8-flash")  # $0.75 / $3.75 per 1M tokens
CLAUDE_EFFORT = "low"      # Claude answering: low effort = less thinking = lower latency and cost
CLAUDE_MAX_TOKENS = 4096
# App default: fail fast, the fallback answers instead of waiting. Batch jobs (evaluation) raise it via the
# env var so the SDK waits out per-minute rate limits (Groq sends "retry after Xs"; the SDK honours up to 60s).
PRIMARY_LLM_MAX_RETRIES = int(os.getenv("PRIMARY_LLM_MAX_RETRIES", "1"))
FALLBACK_LLM_MAX_RETRIES = 2
GPT_OSS_REASONING_EFFORT = "low"  # gpt-oss thinks less before answering: lower latency and cost
CIRCUIT_BREAKER_COOLDOWN_S = 300  # after a primary failure, skip it for 5 min and go straight to the fallback
# USD per 1M tokens (input, output), from the providers' pricing pages on 2026-11-27. Used for cost-per-query.
LLM_PRICES_PER_1M = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "gemini-3.8-flash": (0.75, 3.75),
    "claude-haiku-5-5": (0.10, 0.50),     # Anthropic first-party rate, prompts up to 100K tokens
}
GOVERNANCE_LOG_PATH = Path(__file__).resolve().parent.parent.parent / "cache" / "governance_log.jsonl"
EVAL_SET_PATH = Path(__file__).resolve().parent.parent.parent / "eval" / "golden_qa.xlsx"
EVAL_SET_FULL_PATH = Path(__file__).resolve().parent.parent.parent / "eval" / "golden_qa_full.xlsx"  # 240 Q, 5 per PDF

# Azure Search configuration
VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "chroma")  # "chroma" | "azure_search"
AZURE_SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT", "")
AZURE_SEARCH_INDEX = os.getenv("AZURE_SEARCH_INDEX", "rbi-compliance-chunks")
if VECTOR_BACKEND == "azure_search":  # own manifest, so an Azure build never overwrites the local Chroma one
    INDEX_MANIFEST_PATH = INDEX_MANIFEST_PATH.with_name("pipeline_run_manifest_azure.json")
