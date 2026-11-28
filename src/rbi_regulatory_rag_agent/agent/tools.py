"""Allow-listed LangChain tools the bounded RBI agent may call.

Built with LangChain's @tool decorator and executed by LangGraph's prebuilt ToolNode.
`build_tools(collection, model)` binds the read-only index into the tools via a closure,
so the model only ever sees (and fills in) the real arguments: query, source_file, page...

Every retrieval tool uses response_format="content_and_artifact":
  - content  -> what the LLM reads (short source ID to cite, document, pages, passage text; JSON)
  - artifact -> the RetrievedChunk objects, kept on the ToolMessage and NOT sent to the LLM.
The agent's verify node collects the artifacts from the message history as the run's
*evidence*, and every citation in the final answer must match one of them.
"""
import json
from collections import Counter

from langchain_core.tools import BaseTool, tool

from rbi_regulatory_rag_agent.core.retriever import RetrievedChunk, search

MAX_TOP_K = 10
MAX_PASSAGE_CHARS = 1500
TOOL_NAMES = ("list_documents", "search_rbi_corpus", "fetch_page", "index_status")


def _passages(chunks: list[RetrievedChunk]) -> str:
    return json.dumps({"passages": [
        {"source_id": c.source_id, "document": c.source_file, "pages": f"{c.page_start}-{c.page_end}",
         "text": c.text[:MAX_PASSAGE_CHARS]}
        for c in chunks
    ]}, ensure_ascii=False)


def _error(message: str) -> tuple[str, list]:
    return json.dumps({"error": message}), []


def build_tools(collection, model, status_fn=None) -> list[BaseTool]:
    """Create the allow-list of tools bound to one read-only index.

    `status_fn` is injectable for tests; it defaults to indexing_pipeline.index_status.
    """
    documents: dict[str, int] = {}

    def document_index() -> dict[str, int]:
        if not documents:
            metas = collection.get(include=["metadatas"])["metadatas"]
            documents.update(Counter(m["source_file"] for m in metas))
        return documents

    @tool
    def list_documents() -> str:
        """List all RBI / regulatory documents available in the corpus (exact file names and chunk counts)."""
        docs = document_index()
        return json.dumps({"documents": [{"source_file": n, "chunks": c} for n, c in sorted(docs.items())]})

    @tool(response_format="content_and_artifact", parse_docstring=True)
    def search_rbi_corpus(query: str, source_file: str | None = None, top_k: int = 5) -> tuple[str, list[RetrievedChunk]]:
        """Semantic search for regulatory passages. Use source_file to search inside one document; call several times (one per document or sub-question) for comparisons.

        Args:
            query: What to look for, in regulatory language.
            source_file: Exact file name from list_documents (optional).
            top_k: Passages to return, 1-10. Default 5.
        """
        if not query or not query.strip():
            return _error("query must not be empty")
        if source_file and source_file not in document_index():
            return _error(f"unknown source_file {source_file!r}; call list_documents first")
        top_k = max(1, min(int(top_k), MAX_TOP_K))
        where = {"source_file": source_file} if source_file else None
        try:
            chunks = search(query, collection, model, top_k=top_k, where=where)
        except ValueError as exc:
            return _error(str(exc))
        return _passages(chunks), chunks

    @tool(response_format="content_and_artifact", parse_docstring=True)
    def fetch_page(source_file: str, page: int) -> tuple[str, list[RetrievedChunk]]:
        """Read the full text of one page of a document, e.g. to see the surrounding context of a passage.

        Args:
            source_file: Exact file name from list_documents.
            page: 1-based page number.
        """
        if source_file not in document_index():
            return _error(f"unknown source_file {source_file!r}; call list_documents first")
        page = int(page)
        got = collection.get(
            where={"$and": [
                {"source_file": source_file},
                {"page_start": {"$lte": page}},
                {"page_end": {"$gte": page}},
            ]},
            include=["documents", "metadatas"],
        )
        chunks = [
            RetrievedChunk(cid, meta["doc_id"], text, meta["source_file"], meta["page_start"], meta["page_end"], 1.0)
            for cid, text, meta in zip(got["ids"], got["documents"], got["metadatas"])
        ]
        if not chunks:
            return _error(f"no text found for {source_file} page {page}")
        return _passages(chunks), chunks

    @tool
    def index_status() -> str:
        """Read-only: when the document index was last built and whether any corpus PDF was added, removed or changed since. Use it before answering questions about the latest or current rules."""
        fn = status_fn
        if fn is None:
            from rbi_regulatory_rag_agent.indexing_pipeline import index_status as fn
        status = fn()
        keys = ("built_at_utc", "document_count", "chunk_count", "up_to_date", "reason", "added", "removed", "modified")
        return json.dumps({k: status.get(k) for k in keys})

    tools = [list_documents, search_rbi_corpus, fetch_page, index_status]
    assert tuple(t.name for t in tools) == TOOL_NAMES
    return tools


def evidence_from_messages(messages) -> dict[str, RetrievedChunk]:
    """Every passage any tool returned in this run, keyed by chunk_id (from ToolMessage.artifact)."""
    evidence: dict[str, RetrievedChunk] = {}
    for message in messages:
        for chunk in getattr(message, "artifact", None) or []:
            if isinstance(chunk, RetrievedChunk):
                evidence[chunk.chunk_id] = chunk
    return evidence
