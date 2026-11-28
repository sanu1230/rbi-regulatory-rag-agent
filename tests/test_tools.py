"""LangChain @tool tests against the in-memory Chroma fixture: no downloads, no API."""
import json

from langchain_core.messages import ToolMessage

from rbi_regulatory_rag_agent.agent.tools import MAX_TOP_K, TOOL_NAMES, build_tools, evidence_from_messages


def tools_by_name(collection, embedder, **kw):
    return {t.name: t for t in build_tools(collection, embedder, **kw)}


def call(tool, args, call_id="1"):
    """Invoke a tool the way ToolNode does (with a ToolCall), so content_and_artifact is honoured."""
    return tool.invoke({"type": "tool_call", "name": tool.name, "args": args, "id": call_id})


def test_allow_list_and_schemas(collection, embedder):
    tools = tools_by_name(collection, embedder)
    assert tuple(tools) == TOOL_NAMES
    assert tools["search_rbi_corpus"].args["query"]["description"].startswith("What to look for")
    assert set(tools["fetch_page"].args) == {"source_file", "page"}


def test_list_documents(collection, embedder):
    docs = json.loads(tools_by_name(collection, embedder)["list_documents"].invoke({}))["documents"]
    assert docs == [{"source_file": "KYC.pdf", "chunks": 2}, {"source_file": "Lending.pdf", "chunks": 1}]


def test_search_returns_citations_and_chunks_as_artifact(collection, embedder):
    msg = call(tools_by_name(collection, embedder)["search_rbi_corpus"], {"query": "kyc documents", "top_k": 2})
    assert isinstance(msg, ToolMessage)
    first = json.loads(msg.content)["passages"][0]
    assert (first["document"], first["pages"]) == ("KYC.pdf", "3-4") and first["source_id"].startswith("S-")
    assert {c.chunk_id for c in msg.artifact} == {"k1", "k2"}
    assert set(evidence_from_messages([msg])) == {"k1", "k2"}


def test_search_filters_by_source_file(collection, embedder):
    msg = call(tools_by_name(collection, embedder)["search_rbi_corpus"], {"query": "x", "source_file": "Lending.pdf"})
    assert [p["document"] for p in json.loads(msg.content)["passages"]] == ["Lending.pdf"]


def test_search_rejects_unknown_file_with_no_evidence(collection, embedder):
    msg = call(tools_by_name(collection, embedder)["search_rbi_corpus"], {"query": "x", "source_file": "Made_Up.pdf"})
    assert "unknown source_file" in json.loads(msg.content)["error"]
    assert msg.artifact == []


def test_top_k_is_clamped(collection, embedder):
    msg = call(tools_by_name(collection, embedder)["search_rbi_corpus"], {"query": "kyc", "top_k": 999})
    assert len(msg.artifact) <= MAX_TOP_K


def test_fetch_page_covers_page_ranges(collection, embedder):
    fetch = tools_by_name(collection, embedder)["fetch_page"]
    msg = call(fetch, {"source_file": "KYC.pdf", "page": 4})
    assert [p["pages"] for p in json.loads(msg.content)["passages"]] == ["3-4"]
    assert "error" in json.loads(call(fetch, {"source_file": "KYC.pdf", "page": 99}).content)


def test_index_status_is_read_only_summary(collection, embedder):
    status = {"built_at_utc": "2026-11-25", "up_to_date": False, "reason": "corpus changed",
              "added": ["New.pdf"], "removed": [], "modified": [], "corpus_files": ["big list"]}
    result = json.loads(tools_by_name(collection, embedder, status_fn=lambda: status)["index_status"].invoke({}))
    assert result["up_to_date"] is False and result["added"] == ["New.pdf"]
    assert "corpus_files" not in result  # only the summary reaches the model
