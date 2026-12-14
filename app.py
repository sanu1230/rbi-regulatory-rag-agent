"""Streamlit UI for the RBI Regulatory RAG Agent.

    streamlit run app.py

A thin client over the service layer: every question goes through RBIRegulatoryService.ask(),
the same entry point the CLI and a future API use. The service (vector index, embedding model,
LLM clients, circuit breaker) is created once per server process with st.cache_resource, so
only the first question pays the start-up cost.
"""
import os
import re
import threading
from datetime import date, datetime
from pathlib import Path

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


# Readable citation produced by the verifier: [file.pdf p.12-13]
CITATION_TAG = re.compile(r"\[([^\[\]]+?\.pdf) p\.(\d+)-(\d+)\]")


def number_citations(answer: str) -> tuple[str, list[tuple[str, int, int]]]:
    """Replace each [file p.a-b] tag with a numbered marker [1], [2]... (same source = same number).
    Returns the display text and the sources in marker order."""
    order: dict[tuple[str, int, int], int] = {}

    def marker(m: re.Match) -> str:
        key = (m.group(1).strip(), int(m.group(2)), int(m.group(3)))
        order.setdefault(key, len(order) + 1)
        return f"**[{order[key]}]**"

    text = CITATION_TAG.sub(marker, answer).replace("]****[", "]** **[")  # [1] [2], not [1][2]
    return text, list(order)


def corpus_folder() -> Path:
    from rbi_regulatory_rag_agent.config import DATA_FOLDER  # light import: paths only
    return Path(DATA_FOLDER)


@st.cache_data(show_spinner=False)
def document_library() -> list[dict]:
    """Every PDF in the corpus with its page count and size (cached per server process)."""
    import pymupdf
    docs = []
    for pdf in sorted(corpus_folder().glob("*.pdf")):
        with pymupdf.open(pdf) as d:
            pages = d.page_count
        docs.append({"Document": pdf.name, "Pages": pages, "Size (MB)": round(pdf.stat().st_size / 1e6, 1)})
    return docs


@st.cache_resource
def start_telemetry() -> bool:
    """Azure: send logs, warnings, exceptions and outgoing HTTP calls to Application Insights (once per process).
    Active only when APPLICATIONINSIGHTS_CONNECTION_STRING is set (Container Apps sets it); a no-op locally."""
    if not os.getenv("APPLICATIONINSIGHTS_CONNECTION_STRING"):
        return False
    from azure.monitor.opentelemetry import configure_azure_monitor
    configure_azure_monitor()
    return True


@st.cache_resource(show_spinner="Loading the index and models (first start only, about 20s)...")
def get_service():
    import rbi_regulatory_rag_agent.service as svc
    return svc.RBIRegulatoryService()


# Public-demo cost guard: questions per day across ALL users of this server process (0 = unlimited).
# Set in the hosting environment, e.g. DAILY_QUESTION_LIMIT=200. The provider's own spending limit is the
# hard backstop; this counter resets if the container restarts.
DAILY_QUESTION_LIMIT = int(os.getenv("DAILY_QUESTION_LIMIT", "0"))


@st.cache_resource
def _daily_counter() -> dict:
    return {"day": date.today(), "count": 0, "lock": threading.Lock()}


def take_question_slot() -> bool:
    """Count one question against today's limit; False when the limit is reached."""
    if DAILY_QUESTION_LIMIT <= 0:
        return True
    c = _daily_counter()
    with c["lock"]:
        if c["day"] != date.today():
            c["day"], c["count"] = date.today(), 0
        if c["count"] >= DAILY_QUESTION_LIMIT:
            return False
        c["count"] += 1
        return True


def now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def render_answer(r: dict, answered_at: str | None = None) -> None:
    """Render one AskResponse (as a dict) inside a chat message."""
    if r.get("error"):
        st.error(r["answer"])
    elif not r["grounded"]:
        st.warning(r["answer"])
    else:
        text, sources = number_citations(r["answer"])
        st.markdown(text)
        if sources:
            lines = [f"[{i}] {f}, pages {a}-{b}" if a != b else f"[{i}] {f}, page {a}"
                     for i, (f, a, b) in enumerate(sources, start=1)]
            st.markdown("**Sources**  \n" + "  \n".join(lines))
            passages = [(i, f, a, b, c) for i, (f, a, b) in enumerate(sources, start=1)
                        for c in r.get("contexts", []) if c["source_file"] == f
                        and c["page_start"] <= a and b <= c["page_end"]]
            if passages:
                with st.expander("Show source passages"):
                    shown = set()
                    for i, f, a, b, c in passages:
                        if i in shown:
                            continue
                        shown.add(i)
                        st.markdown(f"**[{i}] {f}, pages {c['page_start']}-{c['page_end']}**")
                        excerpt = " ".join(c["text"].split())
                        st.caption(excerpt[:900] + (" ..." if len(excerpt) > 900 else ""))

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


def documents_tab() -> None:
    """The corpus behind every answer: list + download, so users can read a regulation and ask about it."""
    docs = document_library()
    st.markdown(f"Answers come only from these **{len(docs)} regulatory documents**. Download one, read it, "
                "then come back to the **Ask** tab with your own questions.")
    choice = st.selectbox("Choose a document to download", [d["Document"] for d in docs], key="doc_choice")
    pdf = corpus_folder() / choice
    st.download_button("Download PDF", data=pdf.read_bytes(), file_name=choice, mime="application/pdf",
                       key="download_pdf")
    st.dataframe(docs, hide_index=True, use_container_width=True)


def main() -> None:
    st.title("RBI Regulatory RAG Agent")
    st.caption("Ask about RBI regulations. Answers are cited and verified against the source documents.")
    start_telemetry()

    try:
        service = get_service()
    except Exception as exc:  # e.g. index never built
        st.error(f"Could not start the service: {exc}")
        st.code("python -m rbi_regulatory_rag_agent.indexing_pipeline", language="bash")
        st.stop()

    mode = sidebar(service)
    history = st.session_state.setdefault("history", [])
    ask_tab, docs_tab = st.tabs(["Ask", f"Documents ({len(document_library())})"])

    with docs_tab:
        documents_tab()

    # The chat input stays outside the tabs so it is always pinned at the bottom of the page.
    question = st.chat_input("Ask a question about RBI regulations") or st.session_state.pop("pending", None)

    with ask_tab:
        if not history and not question:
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

        if not question:
            return
        if not take_question_slot():
            st.warning(f"The public demo's daily limit of {DAILY_QUESTION_LIMIT} questions has been reached. "
                       "Please try again tomorrow.")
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
