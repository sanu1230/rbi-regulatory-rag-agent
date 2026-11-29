"""Streamlit UI tests with AppTest and a fake service: no index, no API calls."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import rbi_regulatory_rag_agent.service as svc

APP = str(Path(__file__).resolve().parent.parent / "app.py")


class FakeService:
    status = {"up_to_date": True, "document_count": 48, "chunk_count": 3156, "built_at_utc": "2026-11-25T10:59:06"}

    def __init__(self):
        self.asked = []

    def ask(self, query, mode="auto"):
        self.asked.append((query, mode))
        return svc.AskResponse(
            query=query, answer="Every 2 years for high-risk customers [KYC.pdf p.39-40].", grounded=True,
            mode=mode, answered_by="query_pipeline", fallback_used=False,
            citations=[{"source_file": "KYC.pdf", "page_start": 39, "page_end": 40}],
            model="openai/gpt-oss-120b", llm_calls=1, latency_ms=2600,
        )


@pytest.fixture
def fake(monkeypatch):
    import streamlit as st
    st.cache_resource.clear()  # the app caches the service per process; start each test fresh
    service = FakeService()
    monkeypatch.setattr(svc, "RBIRegulatoryService", lambda: service)
    yield service
    st.cache_resource.clear()


def start():
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    return at


def test_app_loads_with_examples_and_index_status(fake):
    at = start()
    assert not at.exception
    assert at.title[0].value == "RBI Regulatory RAG Agent"
    assert any("Index is up to date" in s.value for s in at.sidebar.success)
    assert len(at.button) >= 3  # example questions + clear


def test_question_shows_answer_sources_and_metrics(fake):
    at = start()
    at.chat_input[0].set_value("What is the KYC timeline?").run()
    assert not at.exception
    assert fake.asked == [("What is the KYC timeline?", "auto")]
    assert any("Every 2 years" in m.value for m in at.markdown)
    assert any("2.6s" in c.value and "gpt-oss" in c.value and "answered " in c.value for c in at.caption)
    assert any(c.value.startswith("sent ") for c in at.caption)


def test_mode_selection_is_passed_to_service(fake):
    at = start()
    at.sidebar.radio[0].set_value("agent").run()
    at.chat_input[0].set_value("Compare KYC and lending").run()
    assert fake.asked[-1] == ("Compare KYC and lending", "agent")


def test_citations_are_numbered_with_a_sources_list(fake):
    at = start()
    at.chat_input[0].set_value("What is the KYC timeline?").run()
    texts = [m.value for m in at.markdown]
    assert any("Every 2 years for high-risk customers **[1]**" in t for t in texts)  # tag replaced by marker
    assert any(t.startswith("**Sources**") and "[1] KYC.pdf, pages 39-40" in t for t in texts)


def test_documents_tab_lists_corpus_with_download(fake):
    at = start()
    assert len(at.tabs) == 2 and at.tabs[1].label.startswith("Documents (48)")
    assert len(at.selectbox[0].options) == 48
    assert at.get("download_button"), "download button missing"
