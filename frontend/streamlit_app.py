"""Streamlit chat for the TT-Metalium documentation assistant (M9; dark chat layout 2026-12-10).

Run (with the backend already running), then open http://localhost:8501:

    python -m streamlit run frontend/streamlit_app.py

The frontend only talks to the backend over HTTP (BACKEND_URL, default
http://127.0.0.1:8000). It never reads or receives the OpenAI key.

Theme colours live in .streamlit/config.toml; the chat layout (bubbles, input pill, source
chips, welcome screen) is the CSS below. Model answers are rendered as plain Markdown, never as
raw HTML; only this file's own markup uses unsafe_allow_html, with every value escaped.
"""

from __future__ import annotations

import html
import os
from typing import Any

import httpx
import streamlit as st

BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
CATEGORIES = {
    "Getting started / programming model": "getting_started_programming_model",
    "Common kernel APIs": "common_kernel_apis",
    "Compute APIs": "compute_apis",
    "Data movement / NoC": "data_movement_noc",
    "Host APIs": "host_apis",
}
SUGGESTIONS = [
    ("Circular buffers", "How do I wait for tiles in a circular buffer?"),
    ("Data movement", "How do I read data from DRAM in a reader kernel?"),
    ("Compute", "How do I add two tiles in a compute kernel?"),
    ("Host setup", "How do I pass runtime arguments to a kernel?"),
]
STATUS_BADGES = {
    "answered": ("Answered", "ok"),
    "not_covered": ("Not covered by the docs", "warn"),
    "not_found": ("Not found in the docs", "warn"),
}
ASSISTANT_AVATAR = ":material/memory:"

CSS = """
<style>
/* Streamlit chrome: transparent header, no deploy button or footer. */
[data-testid="stHeader"] { background: transparent; }
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"], footer { display: none !important; }

/* One centered conversation column. */
[data-testid="stMainBlockContainer"] {
    max-width: 48rem; padding-top: 2.5rem; padding-bottom: 1rem;
}

/* Messages: assistant on the left without a bubble, user on the right in a blue bubble. */
[data-testid="stChatMessage"] { background: transparent; padding: 0.35rem 0; gap: 0.85rem; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    justify-content: flex-end; margin-top: 1.1rem;
}
[data-testid="stChatMessageAvatarUser"] { display: none; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
    [data-testid="stChatMessageContent"] {
    flex: 0 1 auto; max-width: 80%; margin: 0 !important;
    background: #1E3A8A; color: #EFF6FF;
    padding: 0.6rem 1rem; border-radius: 1.25rem 1.25rem 0.35rem 1.25rem;
}
[data-testid="stChatMessageAvatarCustom"] {
    background: linear-gradient(135deg, #3B82F6, #1E40AF); color: #FFFFFF;
    border-radius: 50%;
}

/* Input: a rounded pill pinned to the bottom, blue when focused. */
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: #0A0A0B; }
[data-testid="stBottomBlockContainer"] { max-width: 48rem; padding-bottom: 1.25rem; }
[data-testid="stChatInput"] {
    border-radius: 1.6rem; border: 1px solid #2A2D35; background: #17181C;
    transition: border-color .15s, box-shadow .15s;
}
[data-testid="stChatInput"]:focus-within {
    border-color: #3B82F6; box-shadow: 0 0 0 3px rgba(59, 130, 246, .22);
}
[data-testid="stChatInputSubmitButton"] { border-radius: 50%; }

/* Welcome screen. */
.welcome { text-align: center; margin: 9vh 0 1.75rem; }
.welcome .logo {
    width: 3rem; height: 3rem; margin: 0 auto 1rem; border-radius: 0.9rem;
    display: flex; align-items: center; justify-content: center;
    background: linear-gradient(135deg, #3B82F6, #1E40AF); color: #fff; font-size: 1.4rem;
    box-shadow: 0 8px 30px rgba(59, 130, 246, .35);
}
.welcome h1 { font-size: 1.75rem; font-weight: 600; margin: 0 0 .35rem; padding: 0; }
.welcome p { color: #9AA0A6; margin: 0; }
[class*="st-key-suggest_"] button {
    min-height: 4.6rem; justify-content: flex-start; text-align: left;
    background: #121317; border: 1px solid #24262C; border-radius: 1rem;
    color: #C9CDD2; transition: border-color .15s, background .15s;
}
[class*="st-key-suggest_"] button:hover { border-color: #3B82F6; background: #141B2B; color: #fff; }
[class*="st-key-suggest_"] button > div { justify-content: flex-start; width: 100%; }
[class*="st-key-suggest_"] button [data-testid="stMarkdownContainer"] { text-align: left; }
[class*="st-key-suggest_"] button p { font-size: .92rem; }

/* Answer footer: source chips and a muted status line. */
.srcs { display: flex; flex-wrap: wrap; gap: .4rem; margin: .7rem 0 .2rem; }
.src {
    display: inline-flex; align-items: center; gap: .45rem; max-width: 100%;
    font-size: .8rem; color: #BFD3FE !important; text-decoration: none !important;
    background: #0F1626; border: 1px solid #1E2B47; border-radius: 999px;
    padding: .2rem .75rem .2rem .25rem; white-space: nowrap; overflow: hidden;
    text-overflow: ellipsis; transition: border-color .15s;
}
.src:hover { border-color: #3B82F6; color: #FFFFFF !important; }
.src-label {
    background: #1E3A8A; color: #DBEAFE; border-radius: 999px;
    padding: 0 .45rem; font-weight: 600; font-size: .72rem;
}
.meta { color: #80868B; font-size: .78rem; margin-top: .35rem; }
.badge { border-radius: 999px; padding: .05rem .55rem; margin-right: .4rem; font-weight: 600; }
.badge.ok { background: #0F2A1D; color: #6EE7B7; }
.badge.warn { background: #2D2410; color: #FCD34D; }

/* Sidebar. */
.brand { display: flex; align-items: center; gap: .6rem; font-weight: 600; font-size: 1.05rem;
         margin: -.5rem 0 1rem; }
.brand .logo { width: 1.8rem; height: 1.8rem; border-radius: .55rem; display: flex;
               align-items: center; justify-content: center; color: #fff; font-size: .9rem;
               background: linear-gradient(135deg, #3B82F6, #1E40AF); }
.side-label { color: #80868B; font-size: .72rem; font-weight: 600; letter-spacing: .06em;
              text-transform: uppercase; margin: 1.2rem 0 .3rem; }
.status { font-size: .8rem; color: #9AA0A6; display: flex; align-items: center; gap: .45rem; }
.dot { width: .5rem; height: .5rem; border-radius: 50%; display: inline-block; }
.dot.up { background: #22C55E; box-shadow: 0 0 8px rgba(34, 197, 94, .6); }
.dot.down { background: #EF4444; }
</style>
"""


def ask(question: str, top_k: int, categories: list[str], client: Any = httpx) -> dict[str, Any]:
    """POST /chat; returns the JSON body, or {"error": message} on failure."""
    try:
        response = client.post(
            f"{BACKEND_URL}/chat",
            json={"question": question, "top_k": top_k, "categories": categories},
            timeout=120,
        )
    except httpx.HTTPError:
        return {"error": f"Cannot reach the backend at {BACKEND_URL}. Is it running?"}
    if response.status_code != 200:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = None
        if isinstance(detail, list):  # validation errors
            detail = "; ".join(str(item.get("msg", item)) for item in detail)
        return {"error": f"{detail or 'Request failed'} (HTTP {response.status_code})"}
    return dict(response.json())


@st.cache_data(ttl=30, show_spinner=False)
def backend_health() -> dict[str, Any] | None:
    """GET /health, cached for 30 s; None when the backend is not reachable."""
    try:
        response = httpx.get(f"{BACKEND_URL}/health", timeout=3)
        return dict(response.json()) if response.status_code == 200 else None
    except httpx.HTTPError, ValueError:
        return None


def sources_html(citations: list[dict[str, Any]]) -> str:
    """Source chips. Titles come from crawled pages, so every value is escaped."""
    chips = []
    for citation in citations:
        url = citation["url"] if str(citation["url"]).startswith("https://") else "#"
        page, section = citation["page_title"], citation["section_heading"]
        title = page if not section or section == page else f"{page} · {section}"
        chips.append(
            f'<a class="src" href="{html.escape(url, quote=True)}" target="_blank" '
            f'rel="noopener noreferrer" title="{html.escape(title, quote=True)}">'
            f'<span class="src-label">{html.escape(citation["label"])}</span>'
            f"{html.escape(title)}</a>"
        )
    return f'<div class="srcs">{"".join(chips)}</div>'


def meta_html(result: dict[str, Any]) -> str:
    text, tone = STATUS_BADGES.get(result["status"], (result["status"], "warn"))
    parts = [f"{result['timings_ms'].get('total', 0) / 1000:.1f} s"]
    usage = result.get("usage")
    if usage:
        cost = "cost unknown" if usage["cost_usd"] is None else f"≈${usage['cost_usd']:.5f}"
        parts += [usage["model"], f"{usage['total_tokens']:,} tokens", cost]
    line = html.escape(" · ".join(parts))
    return f'<div class="meta"><span class="badge {tone}">{html.escape(text)}</span>{line}</div>'


def show_result(result: dict[str, Any], debug: bool) -> None:
    if "error" in result:
        st.error(result["error"], icon=":material/error:")
        return
    st.markdown(result["answer"])  # plain Markdown: raw HTML from the model is not rendered
    if result["citations"]:
        st.markdown(sources_html(result["citations"]), unsafe_allow_html=True)
    st.markdown(meta_html(result), unsafe_allow_html=True)
    if result.get("truncated"):
        st.warning("The answer was cut off at the output token limit.")
    if debug:
        with st.expander(f"Retrieved chunks · threshold {result['min_similarity']:.2f}"):
            for chunk in result["chunks"]:
                sent = chunk["label"] or "not sent"
                st.markdown(
                    f"**{chunk['rank']}. {chunk['similarity']:.3f}** ({sent}) "
                    f"[{chunk['page_title']} - {chunk['section_heading']}]({chunk['url']})"
                )
                st.code(chunk["content"][:1500], language="markdown")
            st.json(result["timings_ms"])


def new_chat() -> None:
    st.session_state.history = []


def suggest(question: str) -> None:
    st.session_state.pending = question


def sidebar(health: dict[str, Any] | None) -> tuple[int, list[str], bool]:
    with st.sidebar:
        st.markdown(
            '<div class="brand"><span class="logo">◆</span>TT-Metalium Docs</div>',
            unsafe_allow_html=True,
        )
        st.button("New chat", icon=":material/edit_square:", on_click=new_chat, width="stretch")
        st.markdown('<p class="side-label">Search</p>', unsafe_allow_html=True)
        top_k = st.slider("Chunks to retrieve", 1, 10, 5)
        labels = st.multiselect("Limit to categories", list(CATEGORIES), placeholder="All docs")
        st.markdown('<p class="side-label">Developer</p>', unsafe_allow_html=True)
        debug = st.toggle("Show retrieved chunks", value=False)
        st.markdown('<p class="side-label">Status</p>', unsafe_allow_html=True)
        if health:
            status = (
                f'<span class="dot up"></span>Connected · {health["index_records"]} chunks'
                f" · {html.escape(str(health['model']))}"
                f" · {html.escape(str(health.get('retrieval_mode', 'dense')))} search"
                + (" + reranker" if health.get("reranker") else "")
            )
        else:
            status = f'<span class="dot down"></span>Backend offline ({html.escape(BACKEND_URL)})'
        st.markdown(f'<div class="status">{status}</div>', unsafe_allow_html=True)
    return top_k, [CATEGORIES[label] for label in labels], debug


def welcome() -> None:
    st.markdown(
        '<div class="welcome"><div class="logo">◆</div>'
        "<h1>What do you want to know about TT-Metalium?</h1>"
        "<p>Answers come only from the official documentation, with sources.</p></div>",
        unsafe_allow_html=True,
    )
    columns = st.columns(2)
    for index, (topic, question) in enumerate(SUGGESTIONS):
        columns[index % 2].button(
            f"**{topic}**  \n{question}",
            key=f"suggest_{index}",
            on_click=suggest,
            args=(question,),
            width="stretch",
        )


def main() -> None:
    st.set_page_config(page_title="TT-Metalium Docs Assistant", page_icon="🔷")
    st.html(CSS)
    top_k, categories, debug = sidebar(backend_health())
    history: list[tuple[str, dict[str, Any]]] = st.session_state.setdefault("history", [])
    question = st.chat_input("Ask anything about TT-Metalium...") or st.session_state.pop(
        "pending", None
    )
    if not history and not question:
        welcome()
        return
    for asked, answered in history:
        with st.chat_message("user"):
            st.markdown(asked)
        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            show_result(answered, debug)
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            with st.spinner("Searching the docs..."):
                result = ask(question, top_k, categories)
            show_result(result, debug)
        history.append((question, result))


if __name__ == "__main__":
    main()
