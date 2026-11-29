# RBI Regulatory RAG Agent

An agentic RAG assistant that answers questions on RBI regulations with short, cited and verified answers, for bank and NBFC compliance teams.

**Headline results:** 95% of answers retrieved from the right page · faithfulness 0.91 · about 1.9 s per answer · about $0.45 per 1,000 questions.

---

## Contents
1. [Use case](#1-use-case)
2. [Architecture at a glance](#2-architecture-at-a-glance)
3. [Stage 1: Corpus](#3-stage-1-corpus)
4. [Stage 2: Offline indexing pipeline](#4-stage-2-offline-indexing-pipeline)
5. [Stage 3: Online query pipeline](#5-stage-3-online-query-pipeline)
6. [Stage 4: Agent](#6-stage-4-agent)
7. [Stage 5: Service layer and router](#7-stage-5-service-layer-and-router)
8. [Stage 6: LLM provider layer](#8-stage-6-llm-provider-layer)
9. [Stage 7: User interface](#9-stage-7-user-interface)
10. [Stage 8: Evaluation](#10-stage-8-evaluation)
11. [Stage 9: Testing](#11-stage-9-testing)
12. [Tech stack](#12-tech-stack)
13. [Project structure](#13-project-structure)
14. [How to run](#14-how-to-run)
15. [Interview summary](#15-interview-summary)

---

## 1. Use case

- **Problem:** compliance staff search dozens of long regulatory PDFs by hand to answer questions such as "what is the KYC updation timeline for high-risk customers?".
- **Solution:** the assistant finds the relevant passages, writes a short answer, cites the exact document and pages, and refuses instead of guessing when it cannot support an answer.
- **Scope:** it answers questions *about* regulations. It does not audit an organisation's own policy for compliance.

---

## 2. Architecture at a glance

```
                         regulatory_corpus/  (48 PDFs)
                                   │
  OFFLINE ─ indexing_pipeline.py   ▼   (manual / scheduled / CI; never per query)
  change detection ─▶ ingest ─▶ chunk ─▶ embed ─▶ vector store (Chroma) ─▶ manifest
                                                        │
  ONLINE                                                ▼
  user ─▶ app.py / CLI / API ─▶ service.py ─▶ router (auto mode)
                                      │
                 ┌────────────────────┴────────────────────┐
                 ▼                                         ▼
        query_pipeline.py (fast path)              agent/agent.py (hard questions)
        redact ─ hybrid retrieve ─ generate        tool-calling loop over 4 tools,
        ─ verify ─ (rewrite + retry) ─ respond     max 6 LLM calls ─ verify ─ respond
                 └────────────────────┬────────────────────┘
                                      ▼
                    citation guardrail ─▶ audit log ─▶ AskResponse (JSON)
```

- **Offline:** the index is built once and rebuilt only when a PDF or the index configuration changes.
- **Online:** most questions take the fast path (1 LLM call). Only if it cannot produce a verified answer does the agent take over.

---

## 3. Stage 1: Corpus

48 regulatory PDFs: 2,127 pages, indexed as 3,156 chunks. Stored in `regulatory_corpus/`.

| Group | Count | Examples |
| --- | --- | --- |
| RBI Master Directions and circulars | 10 | KYC Master Direction 2016, Digital Lending Directions 2025, Priority Sector Lending, Interest Rate on Advances, Customer Service Master Circular |
| NBFC Directions 2025 | 31 | KYC, Credit Facilities, Capital Adequacy, Income Recognition and Provisioning, Governance, Resolution of Stressed Assets |
| Other entity Directions | 5 | Core Investment Companies, Housing Finance Companies, Standalone Primary Dealers, Mortgage Guarantee Companies, Non-Operative Financial Holding Companies |
| Data protection | 2 | DPDP Act 2023, DPDP Rules 2025 |

---

## 4. Stage 2: Offline indexing pipeline

`src/rbi_regulatory_rag_agent/indexing_pipeline.py`: builds the searchable index from the PDFs.

| Step | Module | What it does |
| --- | --- | --- |
| 1. Change detection | `indexing_pipeline.py` | SHA-256 of every PDF, compared with the manifest from the last build. Rebuilds only if a PDF was added, removed or modified, or the chunker or embedding model changed. Otherwise exits without touching the index. |
| 2. Ingestion | `core/ingest.py` | Extracts text page by page with PyMuPDF. Cleans it: Unicode NFKC normalisation, re-joins hyphenated line breaks, collapses whitespace while keeping line breaks (clause numbers sit at line starts). Each page keeps its file name, page number and a content hash (`doc_id`). Validates for empty pages and garbled characters. Cached; re-parses only changed files. |
| 3. Chunking | `core/chunker/structure_aware.py` | Splits on the document's own structure: chapter, section, part and annex headings, numbered clauses (`5.12`, `13.`), lettered sub-clauses (`(a)`) and FAQ items. Never splits a clause, skips table-of-contents lines, and prefixes each chunk with its chapter/section breadcrumb so it reads on its own. Max 1,800 characters (about 450 tokens, under the embedding model's 512-token limit); an oversized clause falls back to a fixed split with 150-character overlap. Each chunk records file, start/end page and a stable ID. Cached. |
| 4. Embedding | `core/embedder.py` | Encodes every chunk with `BAAI/bge-small-en-v1.5` (384 dimensions, runs on CPU). Stores a hash of each chunk's text so unchanged chunks are not re-embedded. Cached. |
| 5. Vector store | `core/vector_store.py` | Writes vectors, text and metadata (file, pages, `doc_id`) to a persistent ChromaDB collection with cosine distance. The collection is rebuilt cleanly on each build, so no stale chunks remain. |
| 6. Manifest | `indexing_pipeline.py` | Saves build metadata: timestamp, chunker, embedding model, per-PDF SHA-256, page/chunk/vector counts. Used by change detection and by the read-only `index_status` check. |

A second chunker (`core/chunker/llamaindex_recursive.py`, LlamaIndex recursive splitting) is kept as a swappable alternative, selected in `config.py`.

---

## 5. Stage 3: Online query pipeline

`src/rbi_regulatory_rag_agent/query_pipeline.py`: the fast path. A fixed LangGraph workflow in which plain Python, not the LLM, decides each step.

```
redact ─▶ retrieve (hybrid, top 5) ─▶ generate ─▶ verify ─┬─▶ respond
                                                         ├─▶ rewrite query ─▶ retrieve (top 10) ─▶ generate ─▶ verify
                                                         └─▶ refuse
                                                    every path ─▶ audit log
```

| Step | Module | What it does |
| --- | --- | --- |
| Input guardrail | `core/privacy.py` | Masks account numbers, PAN, Aadhaar and email addresses before the question reaches retrieval, the LLM or the logs. |
| Hybrid retrieval | `core/retriever.py` | Two searches, merged: **dense** (bge embeddings in Chroma, for meaning and paraphrases) and **BM25** (`rank-bm25`, for exact terms such as circular numbers, clause numbers and acronyms). Takes 20 candidates from each and fuses them with Reciprocal Rank Fusion (k = 60), keeping the top 5. The BM25 index is built in memory from the Chroma collection, so it always matches the vector index. |
| Generation | `core/llm_provider.py` | LangChain LCEL chain: `ChatPromptTemplate │ chat model`. Each passage is labelled with a short source ID (e.g. `[S-3fa9c]`) that the model cites instead of copying long file names. The prompt requires 1–4 sentences (under about 120 words), one cited fact per sentence, all conditions, exceptions and provisos, definitions quoted exactly, and no commentary. |
| Output guardrail | `core/verifier.py` | Every citation must point at a passage retrieved for this question. Source IDs are resolved back to file and pages and rewritten as readable citations. An answer with a missing or invalid citation is not shown. |
| Query rewriting | `core/llm_provider.py` | If the first answer fails verification, the LLM rewrites the question (fixes typos, uses formal regulatory terms) and retrieval runs again with 10 passages. The answer still addresses the user's original question. |
| Refusal | `core/verifier.py` | If the retry also fails, the user sees a fixed refusal message instead of an unsupported answer. |
| Audit log | `core/governance.py` | Appends one JSON line per question: timestamp, redacted question and answer, grounded or not, chunk IDs used, model. |

---

## 6. Stage 4: Agent

`src/rbi_regulatory_rag_agent/agent/`: a bounded tool-calling agent (agentic RAG) for comparisons and multi-document questions.

- **Built with:** LangChain `@tool` functions bound to the chat model with `.bind_tools()`, and LangGraph's prebuilt `ToolNode` and `tools_condition` in a ReAct-style loop.
- **Tools (`agent/tools.py`):**

| Tool | Purpose |
| --- | --- |
| `list_documents` | Lists all documents with chunk counts |
| `search_rbi_corpus` | Hybrid search, optionally within one document |
| `fetch_page` | Returns every chunk covering one page of a document |
| `index_status` | Read-only: when the index was built and whether any PDF changed since |

- **Limits:** at most 6 LLM calls per question; at most 4 tool calls per turn; only the 4 tools above can run (unknown tool names are rejected).
- **Evidence:** retrieved passages travel as `ToolMessage` artifacts, which the model doesn't see. The verifier checks every citation against them.
- **Recovery:** if the model returns output the provider cannot parse, the agent feeds its text back with a short nudge and continues, within the same call limit.
- **Safety:** the agent can never rebuild the index. Re-indexing is an offline job only.

---

## 7. Stage 5: Service layer and router

`src/rbi_regulatory_rag_agent/service.py`: the single entry point for the UI, the CLI and any API.

- **Loads once:** the vector index, the embedding model and the LLM clients.
- **Router, `auto` mode:** the fast path runs first. Only if it refuses or errors does the agent take over (fallback routing, also called adaptive RAG). `query_pipeline` and `agent` modes force one path.
- **Response contract (`AskResponse`):** answer, grounded flag, which path and model answered, citations (file and pages), invalid citations, agent tool calls, retrieved passages, latency, LLM calls, stale-index warning, audit timestamp, error.
- **Graceful degradation:** if every model fails, it returns a clean "temporarily unavailable" response instead of an exception.

---

## 8. Stage 6: LLM provider layer

`src/rbi_regulatory_rag_agent/core/llm_provider.py`: the only place chat models are created.

| Element | Detail |
| --- | --- |
| Providers | Groq (`openai/gpt-oss-120b`, default primary), Google Gemini (`gemini-3.8-flash`, default fallback), Anthropic (`claude-haiku-5-5`) |
| Selection | `config.py` defaults, overridable per run with the environment variables `PRIMARY_LLM_PROVIDER`, `LLM_MODEL_NAME` and `FALLBACK_LLM_PROVIDER` (`none` disables the fallback) |
| Fallback | LangChain `.with_fallbacks()`: if the primary fails (5xx, 429, timeout), the same request goes to the fallback. Tools are bound to each model before chaining. |
| Circuit breaker | After a primary outage, the primary is skipped for 5 minutes, so a multi-step agent run pays for an outage once. Malformed-output errors do not trip it. |
| Retries | The primary fails fast in the app; batch jobs let the SDK wait out per-minute rate limits. One retry at a slightly higher temperature when Groq cannot parse the model's output. |
| Observability | With `LANGSMITH_TRACING=true`, every chain, model call and tool call is traced in LangSmith. |

---

## 9. Stage 7: User interface

`app.py`: Streamlit chat app over `service.ask()`.

- A chat with example questions, a routing choice (Auto / Fast path / Agent), and index status in the sidebar.
- Each answer shows: grounded or not, which path and model answered, LLM calls, latency, sent and answered times, an expandable list of sources, the agent's tool calls, and why an answer was refused.
- The service is cached with `st.cache_resource`, so the index and models load once per server process.

---

## 10. Stage 8: Evaluation

Golden sets: `eval/golden_qa_full.xlsx` (240 questions, 5 per PDF, with reference answers and expected document and page) and `eval/golden_qa.xlsx` (50 questions).

### Retrieval: no LLM, all 240 questions

`python -m rbi_regulatory_rag_agent.evaluation --dataset full`

| Metric | Dense only | Hybrid (BM25 + dense) |
| --- | --- | --- |
| Document hit rate | 95.0% | **97.1%** |
| Page hit rate | 90.0% | **94.2%** |
| MRR | 0.761 | **0.824** |

### Answer quality: RAGAS with an LLM judge, 100 random questions

1. `eval/answer_golden.py` produces answers through the real service and saves the answer, passages, tokens, cost and latency for each question. Resumable, budget-capped, and each run goes to its own folder.
2. `eval/run_eval.py` scores the saved answers with RAGAS 0.4, using **Claude Haiku 5.5** as judge. It has a hard spending cap, a disk cache (re-runs never pay twice), and saves results question by question.

Results: Claude Haiku 5.5 answering, 100 random questions (seed 7):

| Metric | Score | Meaning |
| --- | --- | --- |
| Faithfulness | **0.91** | Claims supported by the retrieved passages (hallucination check) |
| Answer relevancy | **0.87** | The answer addresses the question |
| Context precision | **0.89** | Retrieved passages are relevant and ranked well |
| Context recall | **0.95** | Passages contain what the reference answer needs |
| Factual correctness (F1) | 0.65 | Claim overlap with the reference answer; F1 also penalises correct extra detail |
| Page hit / MRR | 95% / 0.85 | End-to-end retrieval on the passages each answer used |
| Answer / refusal / error rate | 100% / 0% / 0% | |
| Latency p50 / p95 | 1.9 s / 3.7 s | |
| Answer cost | $0.45 per 1,000 questions | Judge cost for 100 questions: about $0.25–0.50 |

Caveat: the judge and the answering model are both Haiku, so scores may be slightly favourable.

---

## 11. Stage 9: Testing

89 unit tests (`pytest -v`). They run offline in about 25 seconds with no API calls: a scripted fake chat model and a 3-chunk in-memory index (`tests/conftest.py`).

| File | Covers |
| --- | --- |
| `test_verifier.py` | Citation check: source IDs, wrong pages, missing citations, formatting tolerance |
| `test_agent.py` | Call limit, per-turn tool cap, unknown tools, evidence isolation, PII redaction, parse recovery |
| `test_service.py` | Router, escalation, outage handling, response contract, latency and call counts |
| `test_llm_provider.py` | Providers, fallback, circuit breaker, retries, LCEL chain |
| `test_tools.py` | The 4 agent tools |
| `test_indexing_pipeline.py` | Change detection and rebuild rules |
| `test_query_pipeline.py` | Fast path, query rewrite and retry, refusal |
| `test_retriever.py` | Hybrid search, Reciprocal Rank Fusion, tokenisation, filters |
| `test_app.py` | Streamlit UI (via Streamlit's `AppTest`) |
| `test_privacy.py` | PII redaction |

---

## 12. Tech stack

| Area | Tools |
| --- | --- |
| Language and runtime | Python 3.11, pip and `.venv` |
| PDF parsing | PyMuPDF |
| Chunking | Custom structure-aware chunker; LlamaIndex (alternative) |
| Embeddings | sentence-transformers, `BAAI/bge-small-en-v1.5` (CPU) |
| Vector store | ChromaDB (persistent, cosine) |
| Keyword search | rank-bm25 + Reciprocal Rank Fusion |
| Orchestration | LangGraph (`StateGraph`, `ToolNode`), LangChain (LCEL, `@tool`, `.with_fallbacks()`) |
| LLMs | Groq `gpt-oss-120b`, Gemini `gemini-3.8-flash`, Claude Haiku 5.5 |
| Evaluation | RAGAS 0.4 (Claude Haiku 5.5 judge), custom retrieval metrics, LangSmith |
| UI | Streamlit |
| Testing | pytest |

---

## 13. Project structure

```
src/rbi_regulatory_rag_agent/
  config.py                  paths, models, retrieval settings, prices
  indexing_pipeline.py       offline: change detection, build, manifest
  query_pipeline.py          online fast path (LangGraph)
  service.py                 entry point, router, AskResponse, CLI
  evaluation.py              retrieval evaluation (hit rate, page hit, MRR)
  core/
    ingest.py  chunker/  embedder.py  vector_store.py  retriever.py
    llm_provider.py  verifier.py  privacy.py  governance.py
  agent/
    agent.py                 bounded tool-calling agent (LangGraph)
    tools.py                 the 4 LangChain tools
app.py                       Streamlit UI
eval/
  golden_qa_full.xlsx        240-question golden set
  golden_qa.xlsx             50-question golden set
  answer_golden.py           answer golden questions (resumable, budget-capped)
  run_eval.py                RAGAS evaluation (Claude Haiku judge)
  results/<run>/             answers, scores and summaries per run (gitignored)
tests/                       89 offline unit tests
regulatory_corpus/           the 48 PDFs
cache/                       index, caches, manifest, audit log (gitignored)
```

---

## 14. How to run

```powershell
# Setup
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
# .env: GROQ_API_KEY, GEMINI_API_KEY, ANTHROPIC_API_KEY (optional), LANGSMITH_* (optional)

# Build the index (skips if nothing changed; --force to rebuild, --check to only report)
python -m rbi_regulatory_rag_agent.indexing_pipeline

# Ask from the command line
python -m rbi_regulatory_rag_agent.service --query "What is the periodic updation timeline for KYC?"
python -m rbi_regulatory_rag_agent.service --query "Compare KYC updation with digital lending disclosure rules" --mode agent

# UI
streamlit run app.py

# Tests (offline, free)
pytest -v

# Retrieval evaluation (no LLM)
python -m rbi_regulatory_rag_agent.evaluation --dataset full

# Answer-quality evaluation (paid: about $0.50 for 100 questions with Haiku)
python eval/answer_golden.py --run haiku_100 --sample --size 100 --seed 7 --provider anthropic --model claude-haiku-5-5 --no-fallback --budget 1.00
python eval/run_eval.py --run haiku_100 --sample --budget 0.80
```

---


<!-- 
$RG  = "rg-rbi-rag"
$LOC = "centralindia"
$ACR = "rbiragsk2026"
$ENV = "cae-rbi-rag"
$APP = "rbi-rag-agent" 
-->

