from rbi_regulatory_rag_agent.core.llm_provider import build_prompt
from rbi_regulatory_rag_agent.core.retriever import RetrievedChunk


def test_prompt_contains_citation_tag_and_unredacted_corpus_text():
    chunk = RetrievedChunk("c1", "d1", "Limit is 123456789012 rupees", "x.pdf", 1, 2, 0.9)
    prompt = build_prompt("What is the limit?", [chunk])
    assert f"[{chunk.source_id}] x.pdf, p.1-2" in prompt
    assert "123456789012" in prompt
    assert "Question: What is the limit?" in prompt

def test_generate_runs_lcel_chain_with_fake_chat_model():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from rbi_regulatory_rag_agent.core.llm_provider import generate

    chunk = RetrievedChunk("c1", "d1", "KYC every 2 years", "x.pdf", 1, 2, 0.9)
    answer = generate("How often?", [chunk], "fake-model", llm=FakeListChatModel(responses=["Every 2 years [x.pdf p.1-2]."]))
    assert answer.answer == "Every 2 years [x.pdf p.1-2]."
    assert answer.source_chunk_ids == ["c1"] and answer.model_name == "fake-model"


class _Down(Exception):
    pass


import pytest


@pytest.fixture(autouse=True)
def closed_breaker():
    from rbi_regulatory_rag_agent.core.llm_provider import BREAKER
    BREAKER.reset()
    yield
    BREAKER.reset()


def _fake_models(monkeypatch, primary_fails: bool):
    """Replace Gemini/Groq with LangChain fakes; the primary raises like a 503 if primary_fails."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    import rbi_regulatory_rag_agent.core.llm_provider as lp

    class FailingChatModel(FakeListChatModel):
        def _call(self, *args, **kwargs):
            raise _Down("503 UNAVAILABLE")

    primary = FailingChatModel(responses=["unused"]) if primary_fails else FakeListChatModel(responses=["Gemini [x.pdf p.1-2]."])
    monkeypatch.setattr(lp, "_primary", lambda name: primary)
    monkeypatch.setattr(lp, "_fallback", lambda: FakeListChatModel(responses=["Groq [x.pdf p.1-2]."]))
    monkeypatch.setattr(lp, "_primary_retry", lambda name: None)
    return lp


def test_primary_answers_when_healthy(monkeypatch):
    lp = _fake_models(monkeypatch, primary_fails=False)
    chunk = RetrievedChunk("c1", "d1", "text", "x.pdf", 1, 2, 0.9)
    assert lp.generate("q", [chunk], "gemini").answer.startswith("Gemini")


def test_fallback_model_answers_when_primary_is_down(monkeypatch):
    lp = _fake_models(monkeypatch, primary_fails=True)
    chunk = RetrievedChunk("c1", "d1", "text", "x.pdf", 1, 2, 0.9)
    assert lp.generate("q", [chunk], "gemini").answer.startswith("Groq")


def test_provider_without_key_is_skipped(monkeypatch):
    import rbi_regulatory_rag_agent.core.llm_provider as lp
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    assert lp._make_model("gemini", "gemini-3.8-flash", 1) is None


def test_groq_gpt_oss_gets_low_reasoning_effort(monkeypatch):
    import rbi_regulatory_rag_agent.core.llm_provider as lp
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    model = lp._make_model("groq", "openai/gpt-oss-120b", 1)
    assert model.model_name == "openai/gpt-oss-120b" and model.reasoning_effort == "low"


def test_unknown_provider_is_rejected():
    import pytest as _pytest
    import rbi_regulatory_rag_agent.core.llm_provider as lp
    with _pytest.raises(ValueError):
        lp._make_model("magic", "m", 1)


def test_tools_are_bound_to_every_model_before_chaining(monkeypatch):
    from langchain_core.runnables import RunnableBranch
    import rbi_regulatory_rag_agent.core.llm_provider as lp

    bound = []

    class Bindable:
        def __init__(self, name):
            self.name = name

        def bind_tools(self, tools):
            bound.append(self.name)
            from langchain_core.runnables import RunnableLambda
            return RunnableLambda(lambda x: x)

    monkeypatch.setattr(lp, "_primary", lambda name: Bindable("gemini"))
    monkeypatch.setattr(lp, "_fallback", lambda: Bindable("groq"))
    monkeypatch.setattr(lp, "_primary_retry", lambda name: None)
    chain = lp.get_chat_model("gemini", tools=["t"])
    assert bound == ["gemini", "groq"] and isinstance(chain, RunnableBranch)


def test_circuit_breaker_skips_primary_after_failure(monkeypatch):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    import rbi_regulatory_rag_agent.core.llm_provider as lp

    calls = {"primary": 0}

    class CountingDown(FakeListChatModel):
        def _call(self, *args, **kwargs):
            calls["primary"] += 1
            raise _Down("503 UNAVAILABLE")

    monkeypatch.setattr(lp, "_primary", lambda name: CountingDown(responses=["x"]))
    monkeypatch.setattr(lp, "_fallback", lambda: FakeListChatModel(responses=["Groq"] * 5))
    monkeypatch.setattr(lp, "_primary_retry", lambda name: None)
    breaker = lp.CircuitBreaker(cooldown_s=60)
    llm = lp.get_chat_model("gemini", breaker=breaker)

    assert llm.invoke("q1").text == "Groq" and breaker.is_open()
    assert llm.invoke("q2").text == "Groq" and llm.invoke("q3").text == "Groq"
    assert calls["primary"] == 1  # the outage was paid once, not per call

    breaker.open_until = 0  # cooldown expired -> primary is tried again
    llm.invoke("q4")
    assert calls["primary"] == 2


def test_unparseable_output_is_retried_on_primary_before_fallback(monkeypatch):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    import rbi_regulatory_rag_agent.core.llm_provider as lp

    class ParseError(Exception):
        pass

    class Unparseable(FakeListChatModel):
        def _call(self, *args, **kwargs):
            raise ParseError("400 output_parse_failed")

    monkeypatch.setattr(lp, "_primary", lambda name: Unparseable(responses=["x"]))
    monkeypatch.setattr(lp, "_primary_retry", lambda name: FakeListChatModel(responses=["retry ok"]))
    monkeypatch.setattr(lp, "_fallback", lambda: FakeListChatModel(responses=["fallback"]))
    monkeypatch.setattr(lp, "_parse_error_types", lambda: (ParseError,))
    breaker = lp.CircuitBreaker(cooldown_s=60)
    assert lp.get_chat_model("m", breaker=breaker).invoke("q").text == "retry ok"
    assert not breaker.is_open()  # a parse retry that succeeds is not an outage


def test_parse_failure_does_not_trip_the_breaker():
    from types import SimpleNamespace
    from rbi_regulatory_rag_agent.core.llm_provider import CircuitBreaker, failed_generation
    breaker = CircuitBreaker(cooldown_s=60)
    breaker.trip(SimpleNamespace(error="BadRequestError: 400 'code': 'output_parse_failed'"))
    assert not breaker.is_open()
    breaker.trip(SimpleNamespace(error="503 UNAVAILABLE"))
    assert breaker.is_open()
    assert failed_generation("{'failed_generation': 'Search again.'}") == "Search again."


def test_anthropic_provider_sends_no_temperature(monkeypatch):
    import rbi_regulatory_rag_agent.core.llm_provider as lp
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    model = lp._make_model("anthropic", "claude-haiku-5-5", 2)
    assert model.model == "claude-haiku-5-5" and model.temperature is None
    assert model.output_config == {"effort": "low"}


def test_fallback_can_be_disabled(monkeypatch):
    import rbi_regulatory_rag_agent.core.llm_provider as lp
    monkeypatch.setattr(lp, "FALLBACK_LLM_PROVIDER", "none")
    assert lp._fallback() is None
