"""Router + API-contract tests. Both paths are faked: no index, no Gemini, no log writes."""
from types import SimpleNamespace

import pytest

from rbi_regulatory_rag_agent.core.verifier import REFUSAL_MESSAGE, extract_citations
from rbi_regulatory_rag_agent.service import RBIRegulatoryService

UP_TO_DATE = {"up_to_date": True, "reason": "index is up to date"}


def state(answer, grounded, **extra):
    verification = SimpleNamespace(is_grounded=grounded, invalid_citations=[] if grounded else ["[MISSING_CITATION]"],
                                   citations=list(dict.fromkeys(extract_citations(answer))))
    return {"safe_query": "q", "final_answer": answer if grounded else REFUSAL_MESSAGE,
            "verification": verification, "record": SimpleNamespace(timestamp="t"), **extra}


class Fake:
    def __init__(self, result):
        self.result, self.calls = result, 0

    def ask(self, query):
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def service(pipeline_result, agent_result, status=UP_TO_DATE):
    pipeline, agent = Fake(pipeline_result), Fake(agent_result)
    return RBIRegulatoryService(pipeline=pipeline, agent=agent, status=status), pipeline, agent


GOOD_PIPELINE = state("KYC every 2 years [KYC.pdf p.5-5].", True)
GOOD_AGENT = state("KYC [KYC.pdf p.3-4] vs APR [Lending.pdf p.2-2].", True,
                   tool_trace=[{"tool": "search_rbi_corpus", "args": {}, "error": None}])


def test_auto_uses_query_pipeline_when_grounded():
    svc, pipeline, agent = service(GOOD_PIPELINE, GOOD_AGENT)
    response = svc.ask("q")
    assert response.answered_by == "query_pipeline" and not response.fallback_used
    assert agent.calls == 0
    assert response.citations == [{"source_file": "KYC.pdf", "page_start": 5, "page_end": 5}]


def test_auto_falls_back_to_agent_when_pipeline_refuses():
    svc, pipeline, agent = service(state("", False), GOOD_AGENT)
    response = svc.ask("q")
    assert response.answered_by == "agent" and response.fallback_used and response.grounded
    assert pipeline.calls == 1 and agent.calls == 1
    assert [c["source_file"] for c in response.citations] == ["KYC.pdf", "Lending.pdf"]
    assert response.tool_calls[0]["tool"] == "search_rbi_corpus"


def test_auto_falls_back_when_pipeline_raises():
    svc, _, agent = service(ValueError("No chunks retrieved."), GOOD_AGENT)
    assert svc.ask("q").answered_by == "agent" and agent.calls == 1


def test_both_refuse_returns_refusal_without_citations():
    svc, _, _ = service(state("", False), state("", False))
    response = svc.ask("q")
    assert response.answer == REFUSAL_MESSAGE and not response.grounded and response.citations == []


@pytest.mark.parametrize("mode,expected", [("query_pipeline", "query_pipeline"), ("agent", "agent")])
def test_forced_modes_use_one_path(mode, expected):
    svc, pipeline, agent = service(GOOD_PIPELINE, GOOD_AGENT)
    assert svc.ask("q", mode=mode).answered_by == expected
    assert pipeline.calls + agent.calls == 1


def test_stale_index_adds_warning():
    svc, _, _ = service(GOOD_PIPELINE, GOOD_AGENT, status={"up_to_date": False, "reason": "corpus changed (1 added)"})
    assert "corpus changed" in svc.ask("q").index_warning


def test_bad_input_is_rejected():
    svc, _, _ = service(GOOD_PIPELINE, GOOD_AGENT)
    with pytest.raises(ValueError):
        svc.ask("   ")
    with pytest.raises(ValueError):
        svc.ask("q", mode="magic")


def test_response_is_json_serialisable():
    import json
    svc, _, _ = service(GOOD_PIPELINE, GOOD_AGENT)
    assert json.loads(json.dumps(svc.ask("q").to_dict()))["answered_by"] == "query_pipeline"


def test_all_models_down_returns_unavailable_instead_of_crashing():
    from rbi_regulatory_rag_agent.service import UNAVAILABLE_MESSAGE
    outage = RuntimeError("503 UNAVAILABLE")
    svc, pipeline, agent = service(outage, outage)
    response = svc.ask("My account 123456789012 KYC?")
    assert response.answer == UNAVAILABLE_MESSAGE and response.answered_by == "none"
    assert not response.grounded and "503" in response.error
    assert "123456789012" not in response.query
    assert pipeline.calls == 1 and agent.calls == 1  # auto mode still tried the agent


def test_forced_mode_outage_is_also_graceful():
    svc, _, _ = service(GOOD_PIPELINE, RuntimeError("503"))
    assert svc.ask("q", mode="agent").answered_by == "none"


def test_response_reports_latency_and_model():
    good = dict(GOOD_PIPELINE, answer=SimpleNamespace(model_name="openai/gpt-oss-120b"), attempts=1)
    svc, _, _ = service(good, GOOD_AGENT)
    response = svc.ask("q")
    assert response.latency_ms >= 0 and response.model == "openai/gpt-oss-120b" and response.llm_calls == 1


def test_escalation_counts_llm_calls_of_both_paths():
    refused = dict(state("", False), attempts=2)
    agent_state = dict(GOOD_AGENT, model_calls=2)
    svc, _, _ = service(refused, agent_state)
    assert svc.ask("q").llm_calls == 4
