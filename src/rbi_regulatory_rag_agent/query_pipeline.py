"""ONLINE query pipeline (the fast path): a fixed RAG workflow for direct questions.

Built as a LangGraph StateGraph; generation and query rewriting are LangChain LCEL chains.
No LLM decides the control flow; routing is plain Python. 1 LLM call normally, 3 at most.

    redact (input guardrail) -> retrieve (hybrid) -> generate -> verify (output guardrail)
        -> respond
         | rewrite -> retrieve -> generate -> verify   (one retry: LLM fixes typos / uses regulatory terms,
         |                                               and retrieval widens to top_k=10)
         | refuse -> audit log

The index is built offline by indexing_pipeline.py and passed in; this module never builds it.
"""
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from rbi_regulatory_rag_agent.config import LLM_MODEL_NAME, GOVERNANCE_LOG_PATH
from rbi_regulatory_rag_agent.core.privacy import redact_pii
from rbi_regulatory_rag_agent.core.retriever import search, RetrievedChunk
from rbi_regulatory_rag_agent.core.llm_provider import generate, get_chat_model, rewrite_query, GeneratedAnswer
from rbi_regulatory_rag_agent.core.verifier import verify_citations, VerificationResult, REFUSAL_MESSAGE
from rbi_regulatory_rag_agent.core.governance import govern, GovernanceRecord

TOP_K = 5
RETRY_TOP_K = 10
MAX_ATTEMPTS = 2  # 1 normal try + 1 retry with a rewritten query and wider retrieval


class QueryState(TypedDict, total=False):
    query: str
    safe_query: str
    search_query: str   # what retrieval uses: the redacted question, or its rewrite on retry
    top_k: int
    attempts: int
    llm_calls: int
    results: list[RetrievedChunk]
    answer: GeneratedAnswer
    verification: VerificationResult
    final_answer: str
    record: GovernanceRecord


def build_graph(collection, model, llm=None):
    """Compile the query graph; collection, embedding model and chat model are created once and reused.

    `llm` is injectable for tests; otherwise the Gemini chat model is created on first use."""
    chat = {"llm": llm}

    def get_llm():
        if chat["llm"] is None:
            chat["llm"] = get_chat_model(LLM_MODEL_NAME)
        return chat["llm"]

    def redact(state: QueryState) -> QueryState:
        if not state["query"].strip():
            raise ValueError("Query cannot be empty.")
        safe_query = redact_pii(state["query"])
        return {"safe_query": safe_query, "search_query": safe_query, "top_k": TOP_K, "attempts": 0, "llm_calls": 0}

    def retrieve(state: QueryState) -> QueryState:
        return {"results": search(state["search_query"], collection, model, top_k=state["top_k"])}

    def generate_answer(state: QueryState) -> QueryState:
        answer = generate(state["safe_query"], state["results"], LLM_MODEL_NAME, llm=get_llm())
        return {"answer": answer, "attempts": state["attempts"] + 1, "llm_calls": state["llm_calls"] + 1}

    def verify(state: QueryState) -> QueryState:
        return {"verification": verify_citations(state["answer"], state["results"])}

    def route_after_verify(state: QueryState) -> str:
        if state["verification"].is_grounded:
            return "respond"
        if state["attempts"] < MAX_ATTEMPTS:
            return "rewrite"
        return "refuse"

    def rewrite(state: QueryState) -> QueryState:
        # The answer still addresses the user's question (safe_query); only retrieval uses the rewrite.
        return {"search_query": rewrite_query(state["safe_query"], get_llm()),
                "top_k": RETRY_TOP_K, "llm_calls": state["llm_calls"] + 1}

    def respond(state: QueryState) -> QueryState:
        return {"final_answer": state["verification"].normalized_answer}

    def refuse(state: QueryState) -> QueryState:
        return {"final_answer": REFUSAL_MESSAGE}

    def log(state: QueryState) -> QueryState:
        # Logs the model's original answer (not the refusal) for audit.
        record = govern(state["safe_query"], state["answer"], state["verification"], GOVERNANCE_LOG_PATH)
        return {"record": record}

    graph = StateGraph(QueryState)
    graph.add_node("redact", redact)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate_answer)
    graph.add_node("verify", verify)
    graph.add_node("rewrite", rewrite)
    graph.add_node("respond", respond)
    graph.add_node("refuse", refuse)
    graph.add_node("log", log)

    graph.add_edge(START, "redact")
    graph.add_edge("redact", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges("verify", route_after_verify, ["respond", "rewrite", "refuse"])
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("respond", "log")
    graph.add_edge("refuse", "log")
    graph.add_edge("log", END)
    return graph.compile()


class QueryPipeline:
    """Compile the graph once, then answer many questions against a pre-built index."""

    def __init__(self, collection, model, llm=None):
        self.graph = build_graph(collection, model, llm=llm)

    def ask(self, query: str) -> QueryState:
        return self.graph.invoke({"query": query})
