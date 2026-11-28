"""Streamlit UI for the RBI Regulatory RAG Agent.

    streamlit run app.py

A thin client over the service layer: every question goes through RBIRegulatoryService.ask(),
the same entry point the CLI and a future API use. The service (vector index, embedding model,
LLM clients, circuit breaker) is created once per server process with st.cache_resource, so
only the first question pays the start-up cost.
"""
from datetime import datetime

import streamlit as st

# set_page_config must come first; the heavy imports (torch, chromadb, LangChain) happen inside
# get_service(), so the page draws immediately instead of staying blank while they load.
st.set_page_config(page_title="RBI Regulatory RAG Agent", page_icon="⚖️", layout="wide")

MODE_LABELS = {
    "auto": "Auto (fast path, agent if needed)",
    "query_pipeline": "Fast path only",
    "agent": "Agent only",
}
EXAMPLES = [
    "What is the periodic updation timeline for KYC?",
    "Compare KYC periodic updation with digital lending disclosure rules",
    "What must a Key Fact Statement contain for digital loans?",
]


@st.cache_resource(show_spinner="Loading the index and models (first start only, about 20s)...")
def get_service():
    import rbi_regulatory_rag_agent.service as svc
    return svc.RBIRegulatoryService()


def now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def render_answer(r: dict, answered_at: str | None = None) -> None:
    """Render one AskResponse (as a dict) inside a chat message."""
    if r.get("error"):
        st.error(r["answer"])
    elif not r["grounded"]:
        st.warning(r["answer"])
    else:
        st.markdown(r["answer"])

    meta = [
        ":green[grounded]" if r["grounded"] else ":red[not grounded]",
        f"answered by **{r['answered_by']}**" + (" (escalated)" if r["fallback_used"] and r["answered_by"] == "agent" else ""),
        f"model `{r['model']}`" if r.get("model") else None,
        f"{r['llm_calls']} LLM call{'s' if r['llm_calls'] != 1 else ''}",
        f"{r['latency_ms'] / 1000:.1f}s",
    ]
    if answered_at:
        meta.insert(0, f"answered {answered_at}")
    st.caption(" · ".join(m for m in meta if m))

    if r.get("index_warning"):
        st.info(r["index_warning"])
    if r["citations"]:
        with st.expander(f"Sources ({len(r['citations'])})"):
            for c in r["citations"]:
                st.markdown(f"- **{c['source_file']}**, pages {c['page_start']}-{c['page_end']}")
    if r["tool_calls"]:
        with st.expander(f"Agent tool calls ({len(r['tool_calls'])})"):
            for step in r["tool_calls"]:
                line = f"`{step['tool']}({step['args']})`"
                st.markdown(f"- {line}" + (f"  :red[error: {step['error'][:120]}]" if step.get("error") else ""))
    if r["invalid_citations"] and not r["grounded"]:
        with st.expander("Why was this refused?"):
            st.markdown("These citations did not match any retrieved passage:")
            for c in r["invalid_citations"]:
                st.markdown(f"- `{c}`")


def sidebar(service) -> str:
    with st.sidebar:
        st.header("Settings")
        mode = st.radio("Routing", list(MODE_LABELS), format_func=MODE_LABELS.get, key="mode")

        st.header("Index")
        status = service.status
        if status.get("up_to_date", True):
            st.success("Index is up to date")
        else:
            st.warning(f"Index may be out of date: {status.get('reason')}")
        st.caption(
            f"{status.get('document_count', '?')} documents · {status.get('chunk_count', '?')} chunks  \n"
            f"built {str(status.get('built_at_utc') or 'never')[:16].replace('T', ' ')} UTC"
        )

        if st.button("Clear conversation", use_container_width=True):
            st.session_state.history = []
            st.rerun()

        st.divider()
        st.caption(
            "Answers come only from the indexed RBI documents, and every citation is checked against "
            "the passages retrieved for that question. Not legal advice: confirm with the source document."
        )
    return mode


def main() -> None:
    st.title("RBI Regulatory RAG Agent")
    st.caption("Ask about RBI regulations. Answers are cited and verified against the source documents.")

    try:
        service = get_service()
    except Exception as exc:  # e.g. index never built
        st.error(f"Could not start the service: {exc}")
        st.code("python -m rbi_regulatory_rag_agent.indexing_pipeline", language="bash")
        st.stop()

    mode = sidebar(service)
    history = st.session_state.setdefault("history", [])

    if not history:
        st.markdown("**Try an example:**")
        cols = st.columns(len(EXAMPLES))
        for col, example in zip(cols, EXAMPLES):
            if col.button(example, use_container_width=True):
                st.session_state.pending = example
                st.rerun()

    for turn in history:
        with st.chat_message("user"):
            st.markdown(turn["question"])
            st.caption(f"sent {turn['sent_at']}")
        with st.chat_message("assistant"):
            render_answer(turn["response"], turn["answered_at"])

    question = st.chat_input("Ask a question about RBI regulations") or st.session_state.pop("pending", None)
    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)
        sent_at = now()
        st.caption(f"sent {sent_at}")
    with st.chat_message("assistant"):
        with st.spinner("Searching the RBI corpus..."):
            try:
                response = service.ask(question, mode=mode).to_dict()
            except ValueError as exc:  # empty question / bad mode
                st.error(str(exc))
                return
        answered_at = now()
        render_answer(response, answered_at)
    history.append({"question": question, "response": response, "sent_at": sent_at, "answered_at": answered_at})


main()
