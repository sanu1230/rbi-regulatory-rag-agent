"""Bounded-agent tests with a scripted fake LangChain chat model: real ToolNode + real tools, no API, no log writes."""
import uuid
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage

import rbi_regulatory_rag_agent.agent.agent as agent
from rbi_regulatory_rag_agent.core.verifier import REFUSAL_MESSAGE


def tool_call(*calls):
    """AIMessage asking for one or more tool calls: tool_call(("search_rbi_corpus", {"query": "kyc"}), ...)."""
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": args, "id": uuid.uuid4().hex, "type": "tool_call"} for name, args in calls
    ])


def final(text):
    return AIMessage(content=text)


class FakeChatModel:
    """Stands in for ChatGoogleGenerativeAI: bind_tools() records the tools, invoke() replays a script."""

    def __init__(self, script):
        self.script = iter(script)
        self.requests = []
        self.bound_tools = None

    def bind_tools(self, tools):
        self.bound_tools = [t.name for t in tools]
        return self

    def invoke(self, messages, config=None):
        self.requests.append(messages)
        step = next(self.script)
        if isinstance(step, Exception):
            raise step
        return step


@pytest.fixture(autouse=True)
def no_logging(monkeypatch):
    monkeypatch.setattr(agent, "govern", lambda q, a, v, p: SimpleNamespace(timestamp="t"))


def run(collection, embedder, script, query="Compare KYC and lending rules"):
    llm = FakeChatModel(script)
    state = agent.RegulatoryAgent(collection, embedder, llm=llm).ask(query)
    return state, llm


def test_tool_then_grounded_answer(collection, embedder):
    state, llm = run(collection, embedder, [
        tool_call(("search_rbi_corpus", {"query": "kyc", "source_file": "KYC.pdf"})),
        tool_call(("search_rbi_corpus", {"query": "apr", "source_file": "Lending.pdf"})),
        final("KYC needs OVDs [KYC.pdf p.3-4]; lenders disclose APR [Lending.pdf p.2-2]."),
    ])
    assert llm.bound_tools == ["list_documents", "search_rbi_corpus", "fetch_page", "index_status"]
    assert state["verification"].is_grounded
    assert state["final_answer"].startswith("KYC needs OVDs")
    assert [t["tool"] for t in state["tool_trace"]] == ["search_rbi_corpus", "search_rbi_corpus"]
    assert state["model_calls"] == 3


def test_parallel_tool_calls_in_one_turn(collection, embedder):
    state, _ = run(collection, embedder, [
        tool_call(("search_rbi_corpus", {"query": "kyc", "source_file": "KYC.pdf"}),
                  ("search_rbi_corpus", {"query": "apr", "source_file": "Lending.pdf"})),
        final("OVDs [KYC.pdf p.3-4]; APR [Lending.pdf p.2-2]."),
    ])
    assert state["verification"].is_grounded and state["model_calls"] == 2


def test_citation_not_returned_by_tools_is_refused(collection, embedder):
    state, _ = run(collection, embedder, [
        tool_call(("search_rbi_corpus", {"query": "kyc", "source_file": "KYC.pdf"})),
        final("Lenders disclose APR [Lending.pdf p.2-2]."),  # never retrieved in this run
    ])
    assert not state["verification"].is_grounded
    assert state["final_answer"] == REFUSAL_MESSAGE


def test_answer_without_any_tool_call_is_refused(collection, embedder):
    state, _ = run(collection, embedder, [final("From memory: KYC is required [KYC.pdf p.3-4].")])
    assert state["final_answer"] == REFUSAL_MESSAGE


def test_step_limit_stops_loop_and_refuses(collection, embedder):
    script = [tool_call(("list_documents", {})) for _ in range(agent.MAX_MODEL_CALLS + 5)]
    state, llm = run(collection, embedder, script)
    assert state["model_calls"] == agent.MAX_MODEL_CALLS
    assert len(llm.requests) == agent.MAX_MODEL_CALLS
    assert state["final_answer"] == REFUSAL_MESSAGE


def test_tool_calls_per_turn_are_capped(collection, embedder):
    many = [("list_documents", {})] * (agent.MAX_TOOL_CALLS_PER_TURN + 3)
    state, _ = run(collection, embedder, [tool_call(*many), final("No answer.")])
    assert len(state["tool_trace"]) == agent.MAX_TOOL_CALLS_PER_TURN


def test_disallowed_tool_is_traced_as_error(collection, embedder):
    state, _ = run(collection, embedder, [tool_call(("drop_database", {})), final("Cannot answer.")])
    assert "not a valid tool" in state["tool_trace"][0]["error"]
    assert state["final_answer"] == REFUSAL_MESSAGE


def test_bad_tool_arguments_go_back_to_model_as_error(collection, embedder):
    state, llm = run(collection, embedder, [tool_call(("fetch_page", {"wrong": 1})), final("Cannot answer.")])
    assert state["tool_trace"][0]["error"]
    assert llm.requests[1][-1].status == "error"  # the model saw the error and could retry


def test_query_is_redacted_before_model_sees_it(collection, embedder):
    _, llm = run(collection, embedder, [final("No.")], query="My account 123456789012 KYC status?")
    first_user_message = next(m for m in llm.requests[0] if isinstance(m, HumanMessage))
    assert "123456789012" not in first_user_message.content
    assert "[REDACTED_ACCOUNT_NUMBER]" in first_user_message.content


def test_each_ask_starts_with_fresh_evidence(collection, embedder):
    bot = agent.RegulatoryAgent(collection, embedder, llm=FakeChatModel([
        tool_call(("search_rbi_corpus", {"query": "kyc"})), final("A [KYC.pdf p.3-4]."),
        final("B [KYC.pdf p.3-4]."),  # second question cites evidence from the first -> must refuse
    ]))
    assert bot.ask("q1")["verification"].is_grounded
    assert bot.ask("q2")["final_answer"] == REFUSAL_MESSAGE


def test_unparseable_reply_is_recovered_with_a_nudge(collection, embedder):
    parse_error = RuntimeError("Error code: 400 - {'error': {'code': 'output_parse_failed', "
                               "'failed_generation': 'Need definition. Search again.'}}")
    state, llm = run(collection, embedder, [
        parse_error,
        tool_call(("search_rbi_corpus", {"query": "kyc", "source_file": "KYC.pdf"})),
        final("KYC needs OVDs [KYC.pdf p.3-4]."),
    ])
    assert state["verification"].is_grounded and state["model_calls"] == 3
    assert any("could not be processed" in str(m.content) for m in llm.requests[1])


def test_other_errors_still_raise(collection, embedder):
    with pytest.raises(RuntimeError, match="503"):
        run(collection, embedder, [RuntimeError("503 UNAVAILABLE")])
