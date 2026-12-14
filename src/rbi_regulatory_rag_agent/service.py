"""Service layer: the single entry point (facade) for every caller (CLI, Streamlit, an API, a parent agent).

    load_index()  ->  RBIRegulatoryService.ask(query, mode)  ->  AskResponse (the API contract)

Query router, mode="auto" (fallback routing / adaptive RAG):
    1. run the query pipeline (fast path, 1-2 Gemini calls);
    2. only if it refuses (answer failed the citation check) or errors, hand the question to the
       bounded agent (up to 6 Gemini calls), which can search document by document.
mode="query_pipeline" or mode="agent" forces one path (useful for evaluation and debugging).

    python -m rbi_regulatory_rag_agent.service --query "What is the KYC periodic updation timeline?"
    python -m rbi_regulatory_rag_agent.service --query "Compare KYC and digital lending rules" --mode agent
    python -m rbi_regulatory_rag_agent.service --show-graph agent
"""
import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass, field

import chromadb

from rbi_regulatory_rag_agent.config import VECTOR_STORE_PATH, VECTOR_COLLECTION_NAME, EMBEDDING_MODEL_NAME, VECTOR_BACKEND
from rbi_regulatory_rag_agent.core.embedder import load_model
from rbi_regulatory_rag_agent.core.privacy import redact_pii
from rbi_regulatory_rag_agent.core.verifier import REFUSAL_MESSAGE
from rbi_regulatory_rag_agent.query_pipeline import QueryPipeline, build_graph as build_query_graph
from rbi_regulatory_rag_agent.agent.agent import RegulatoryAgent, build_graph as build_agent_graph
from rbi_regulatory_rag_agent.agent.tools import build_tools, evidence_from_messages
from rbi_regulatory_rag_agent.indexing_pipeline import index_status


MODES = ("auto", "query_pipeline", "agent")
UNAVAILABLE_MESSAGE = (
    "The answering service is temporarily unavailable (the language models could not be reached). "
    "Please try again in a few minutes."
)

__all__ = ["AskResponse", "RBIRegulatoryService", "load_index", "MODES", "REFUSAL_MESSAGE", "UNAVAILABLE_MESSAGE"]


@dataclass
class AskResponse:
    """API contract: the same shape whichever path answered."""
    query: str                      # PII-redacted query, as the model saw it
    answer: str                     # the answer, or REFUSAL_MESSAGE
    grounded: bool                  # passed the citation check (output guardrail)
    mode: str                       # mode the caller asked for
    answered_by: str                # "query_pipeline" | "agent" | "none" (both failed)
    fallback_used: bool             # auto mode escalated from the query pipeline to the agent
    citations: list[dict] = field(default_factory=list)   # [{source_file, page_start, page_end}]
    invalid_citations: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)  # agent tool trace (empty for the query pipeline)
    index_warning: str | None = None  # set when the corpus changed after the index was built
    audit_timestamp: str | None = None
    error: str | None = None          # set when no answer could be produced (e.g. LLM provider outage)
    model: str | None = None          # model that produced the answer (shows when the fallback LLM answered)
    llm_calls: int = 0                # LLM calls in total (both paths when auto mode escalated)
    latency_ms: int = 0               # end-to-end time of ask(), including a failed first path in auto mode
    contexts: list[dict] = field(default_factory=list)  # passages the answer was based on (for eval / UI)

    def to_dict(self) -> dict:
        return asdict(self)

def load_index():
    """Open the already-built collection and load the embedding model once (read-only)."""
    if VECTOR_BACKEND == "azure_search":
        from rbi_regulatory_rag_agent.core.azure_search_store import open_azure_collection
        return open_azure_collection(), load_model(EMBEDDING_MODEL_NAME)
    client = chromadb.PersistentClient(path=str(VECTOR_STORE_PATH))
    collection = client.get_collection(VECTOR_COLLECTION_NAME)  # raises if never built
    if collection.count() == 0:
        raise RuntimeError("Vector store is empty. Run: python -m rbi_regulatory_rag_agent.indexing_pipeline")
    model = load_model(EMBEDDING_MODEL_NAME)
    return collection, model


class RBIRegulatoryService:
    """Load the index once, then answer many questions through the router."""

    def __init__(self, collection=None, model=None, *, llm=None, status=None, pipeline=None, agent=None):
        if (pipeline is None or agent is None) and (collection is None or model is None):
            collection, model = load_index()
        self.pipeline = pipeline or QueryPipeline(collection, model, llm=llm)
        self.agent = agent or RegulatoryAgent(collection, model, llm=llm)
        self.status = status if status is not None else index_status()

    def ask(self, query: str, mode: str = "auto") -> AskResponse:
        started = time.perf_counter()
        response = self._ask(query, mode)
        response.latency_ms = round((time.perf_counter() - started) * 1000)
        return response

    def _ask(self, query: str, mode: str) -> AskResponse:
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}; choose from {MODES}")
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        try:
            if mode == "agent":
                return self._from_agent(self.agent.ask(query), mode, fallback_used=False)
            if mode == "query_pipeline":
                return self._from_pipeline(self.pipeline.ask(query), mode)

            try:
                first = self._from_pipeline(self.pipeline.ask(query), mode)
            except Exception as exc:  # nothing retrieved, empty reply, LLM outage...: let the agent try
                logging.warning("Query pipeline failed, escalating to agent: %s: %s", type(exc).__name__, exc)
                first = None
            if first is not None and first.grounded:
                return first
            escalated = self._from_agent(self.agent.ask(query), mode, fallback_used=True)
            escalated.llm_calls += first.llm_calls if first is not None else 0  # count both paths
            return escalated
        except Exception as exc:  # every model (primary + fallback) failed: degrade, don't crash the caller
            logging.error("No answer produced: %s: %s", type(exc).__name__, exc)
            return self._unavailable(query, mode, exc)

    def _unavailable(self, query: str, mode: str, exc: Exception) -> AskResponse:
        return AskResponse(
            query=redact_pii(query), answer=UNAVAILABLE_MESSAGE, grounded=False, mode=mode,
            answered_by="none", fallback_used=mode == "auto",
            error=f"{type(exc).__name__}: {str(exc)[:300]}",
        )

    # ---- state -> contract -------------------------------------------------

    def _from_pipeline(self, state: dict, mode: str) -> AskResponse:
        return self._response(state, mode, answered_by="query_pipeline", fallback_used=False, tool_calls=[])

    def _from_agent(self, state: dict, mode: str, fallback_used: bool) -> AskResponse:
        return self._response(state, mode, answered_by="agent", fallback_used=fallback_used,
                              tool_calls=state.get("tool_trace", []))

    def _response(self, state, mode, answered_by, fallback_used, tool_calls) -> AskResponse:
        verification = state["verification"]
        grounded = verification.is_grounded
        citations = [
            {"source_file": f, "page_start": s, "page_end": e}
            for f, s, e in verification.citations
        ] if grounded else []
        return AskResponse(
            query=state["safe_query"],
            answer=state["final_answer"],
            grounded=grounded,
            mode=mode,
            answered_by=answered_by,
            fallback_used=fallback_used,
            citations=citations,
            invalid_citations=list(verification.invalid_citations),
            tool_calls=tool_calls,
            index_warning=None if self.status.get("up_to_date", True)
            else f"Index may be out of date: {self.status.get('reason')}",
            audit_timestamp=getattr(state.get("record"), "timestamp", None),
            model=getattr(state.get("answer"), "model_name", None),
            contexts=[
                {"chunk_id": c.chunk_id, "source_file": c.source_file, "page_start": c.page_start,
                 "page_end": c.page_end, "text": c.text}
                for c in (state.get("results") or list(evidence_from_messages(state.get("messages", [])).values()))
            ],
            llm_calls=state.get("model_calls", state.get("llm_calls", state.get("attempts", 0))),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the RBI Regulatory RAG Agent a question.")
    parser.add_argument("--query", help="Question to answer (calls Gemini).")
    parser.add_argument("--mode", choices=MODES, default="auto")
    parser.add_argument("--json", action="store_true", help="Print the full AskResponse as JSON.")
    parser.add_argument("--show-graph", choices=("query_pipeline", "agent"),
                        help="Print that graph as Mermaid and exit (no index, no API).")
    args = parser.parse_args()

    if args.show_graph == "query_pipeline":
        print(build_query_graph(None, None).get_graph().draw_mermaid())
        return
    if args.show_graph == "agent":
        print(build_agent_graph(build_tools(None, None)).get_graph().draw_mermaid())
        return
    if not args.query:
        parser.error("Pass --query or --show-graph.")

    started = time.perf_counter()
    service = RBIRegulatoryService()
    startup_s = time.perf_counter() - started
    response = service.ask(args.query, mode=args.mode)
    if args.json:
        print(json.dumps(response.to_dict(), indent=2, ensure_ascii=False))
        return
    print("Query:", response.query)
    for step in response.tool_calls:
        print(f"  tool: {step['tool']}({step['args']})" + (f"  ERROR: {step['error']}" if step.get("error") else ""))
    print("\n" + response.answer)
    print(f"\nGrounded: {response.grounded} | answered by: {response.answered_by}"
          + (" (fallback from query pipeline)" if response.fallback_used else ""))
    for c in response.citations:
        print(f"  cited: {c['source_file']} p.{c['page_start']}-{c['page_end']}")
    if response.invalid_citations:
        print("Invalid citations:", response.invalid_citations)
    if response.error:
        print("ERROR:", response.error)
    if response.index_warning:
        print("WARNING:", response.index_warning)
    print("Logged at:", response.audit_timestamp)
    print(f"Model: {response.model} | LLM calls: {response.llm_calls} | "
          f"answer time: {response.latency_ms / 1000:.1f}s | startup (index + model load): {startup_s:.1f}s")


if __name__ == "__main__":
    main()
