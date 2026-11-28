"""Query-pipeline routing tests. search/generate/govern are faked: no index, no Gemini, no log writes."""
import pytest

import rbi_regulatory_rag_agent.query_pipeline as qp
from rbi_regulatory_rag_agent.core.llm_provider import GeneratedAnswer
from rbi_regulatory_rag_agent.core.verifier import REFUSAL_MESSAGE
from rbi_regulatory_rag_agent.core.retriever import RetrievedChunk

CHUNK = RetrievedChunk("c1", "d1", "text", "KYC.pdf", 3, 4, 0.9)
GOOD = "Claim [KYC.pdf p.3-4]"
BAD = "Claim [KYC.pdf p.9-9]"


@pytest.fixture
def fake_pipeline(monkeypatch):
    calls = {"top_k": [], "queries": []}

    def fake_search(query, collection, model, top_k):
        calls["top_k"].append(top_k)
        calls["queries"].append(query)
        return [CHUNK]

    monkeypatch.setattr(qp, "search", fake_search)
    monkeypatch.setattr(qp, "rewrite_query", lambda q, llm: "REWRITTEN " + q)
    monkeypatch.setattr(qp, "govern", lambda q, a, v, p: "record")

    def make(answers):
        replies = iter(answers)
        monkeypatch.setattr(qp, "generate", lambda q, c, m, llm=None: GeneratedAnswer(q, next(replies), ["c1"], m))
        return qp.QueryPipeline(collection=object(), model=object(), llm=object()), calls

    return make


def test_grounded_first_try(fake_pipeline):
    bot, calls = fake_pipeline([GOOD])
    state = bot.ask("What is KYC?")
    assert state["final_answer"] == GOOD
    assert state["attempts"] == 1
    assert calls["top_k"] == [qp.TOP_K]


def test_retry_with_wider_retrieval_then_grounded(fake_pipeline):
    bot, calls = fake_pipeline([BAD, GOOD])
    state = bot.ask("What is KYC?")
    assert state["final_answer"] == GOOD
    assert state["attempts"] == 2
    assert calls["top_k"] == [qp.TOP_K, qp.RETRY_TOP_K]


def test_refuses_after_max_attempts(fake_pipeline):
    bot, _ = fake_pipeline([BAD, BAD])
    state = bot.ask("What is KYC?")
    assert state["final_answer"] == REFUSAL_MESSAGE
    assert state["attempts"] == qp.MAX_ATTEMPTS


def test_query_is_redacted_before_search(fake_pipeline):
    bot, calls = fake_pipeline([GOOD])
    bot.ask("My account 123456789012 needs KYC")
    assert "123456789012" not in calls["queries"][0]


def test_retry_searches_with_rewritten_query_but_answers_original(fake_pipeline):
    bot, calls = fake_pipeline([BAD, GOOD])
    state = bot.ask("what are the reapeal privisions")
    assert calls["queries"] == ["what are the reapeal privisions", "REWRITTEN what are the reapeal privisions"]
    assert state["answer"].query == "what are the reapeal privisions"  # the answer is to the user's question
    assert state["llm_calls"] == 3  # generate + rewrite + generate


def test_grounded_first_try_makes_one_llm_call(fake_pipeline):
    bot, _ = fake_pipeline([GOOD])
    assert bot.ask("What is KYC?")["llm_calls"] == 1
