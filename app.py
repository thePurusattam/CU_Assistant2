import os
import sys
import time

import pandas as pd
import streamlit as st

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from modules.database import (
    init_db, list_sessions, create_session,
    get_messages_with_citations,
    save_message, save_message_with_citations,
    rename_session, delete_session,
)
from modules.retriever import retrieve_chunks
from modules.generator_gemini import generate_answer_stream
from scripts.index_all import (
    reindex_all, index_single_pdf, delete_pdf_from_index, list_indexed_sources,
)

# ── Bootstrap ──────────────────────────────────────────────────────────────────
init_db()

favicon_path = os.path.join("assets", "CU_Favicon.png")
logo_path    = os.path.join("assets", "cu_logo.png")

st.set_page_config(
    page_title="CU Hero",
    page_icon=favicon_path,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session state defaults ─────────────────────────────────────────────────────
sessions = list_sessions()
if "active_chat" not in st.session_state:
    st.session_state.active_chat = sessions[0][0] if sessions else create_session("Chat 1")
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False
if "renaming_chat" not in st.session_state:
    st.session_state.renaming_chat = None
if "pipeline_trace" not in st.session_state:
    st.session_state.pipeline_trace = None
if "last_chunks" not in st.session_state:
    st.session_state.last_chunks = []

# ── Theme CSS ──────────────────────────────────────────────────────────────────
DARK_CSS = """
<style>
:root {
  --bg:              #0e0e0e;
  --surface:         #1a1a1a;
  --surface2:        #242424;
  --accent:          #8b0000;
  --accent-light:    #c0392b;
  --accent-faint:    rgba(139,0,0,0.15);
  --text:            #f0f0f0;
  --subtext:         #aaaaaa;
  --border:          rgba(255,255,255,0.08);
  --bubble-user-bg:  linear-gradient(135deg,#2c2c2c,#3d3d3d);
  --bubble-user-fg:  #ffffff;
  --bubble-ai-bg:    linear-gradient(135deg,#3d0000,#5a0000);
  --bubble-ai-fg:    #ffe8e8;
  --tag-bg:          rgba(139,0,0,0.25);
  --tag-fg:          #ffaaaa;
  --step-bg:         #1e1e1e;
  --step-border:     #8b0000;
  --step-active-bg:  #3d0000;
}
/* Force dark backgrounds on Streamlit native elements when in dark mode */
html, body,
[data-testid="stApp"],
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottom"] > div > div {
  background-color: #0e0e0e !important;
  color: #f0f0f0 !important;
}
</style>
"""

LIGHT_CSS = """
<style>
:root {
  --bg:              #f4f4f4;
  --surface:         #ffffff;
  --surface2:        #f0eeee;
  --accent:          #8b0000;
  --accent-light:    #c0392b;
  --accent-faint:    rgba(139,0,0,0.10);
  --text:            #1a1a1a;
  --subtext:         #555555;
  --border:          rgba(0,0,0,0.12);
  --bubble-user-bg:  linear-gradient(135deg,#ffffff,#f2f2f2);
  --bubble-user-fg:  #1a1a1a;
  --bubble-ai-bg:    linear-gradient(135deg,#fff8f8,#ffe8e8);
  --bubble-ai-fg:    #4a0000;
  --tag-bg:          rgba(139,0,0,0.13);
  --tag-fg:          #8b0000;
  --step-bg:         #ffffff;
  --step-border:     #c0392b;
  --step-active-bg:  #ffe6e6;
}
</style>
"""

COMMON_CSS = """
<style>
/* ── Global ── */
html, body, [data-testid="stAppViewContainer"] {
  background: var(--bg) !important;
  color: var(--text) !important;
  font-family: 'Segoe UI', system-ui, sans-serif;
}
[data-testid="stMain"] {background: var(--bg) !important;}
[data-testid="stHeader"] {background: transparent !important;}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #6b0000, #8b0000, #a30000) !important;
  padding: 1rem 0.8rem !important;
}
[data-testid="stSidebar"] * {color: #fff !important;}
[data-testid="stSidebar"]::-webkit-scrollbar {display:none;}
[data-testid="stSidebar"] .stButton>button {
  background: rgba(255,255,255,0.12) !important;
  border: 1px solid rgba(255,255,255,0.2) !important;
  border-radius: 8px !important;
  color: #fff !important;
  font-weight: 600 !important;
  transition: all .15s;
}
[data-testid="stSidebar"] .stButton>button:hover {
  background: rgba(255,255,255,0.28) !important;
  transform: scale(1.02);
}

/* ── Tabs ── */
[data-testid="stTabs"] [role="tab"] {
  font-weight: 600;
  color: var(--subtext) !important;
  border-bottom: 2px solid transparent;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
  color: var(--accent-light) !important;
  border-bottom: 2px solid var(--accent-light);
}
[data-testid="stTabContent"] {padding-top: 1rem;}

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
  border-radius: 12px !important;
  margin-bottom: 6px !important;
}
[data-testid="stChatMessage"][data-message-author-role="user"] {
  background: var(--bubble-user-bg) !important;
  color: var(--bubble-user-fg) !important;
  border: 1px solid var(--border) !important;
  box-shadow: 0 1px 4px rgba(0,0,0,0.06) !important;
}
[data-testid="stChatMessage"][data-message-author-role="assistant"] {
  background: var(--bubble-ai-bg) !important;
  color: var(--bubble-ai-fg) !important;
  border: 1px solid var(--border) !important;
  box-shadow: 0 1px 4px rgba(0,0,0,0.06) !important;
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] code {
  color: inherit !important;
}

/* ── Inputs ── */
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottom"] > div > div {
  background: var(--bg) !important;
  border-top: 1px solid var(--border) !important;
}
[data-testid="stChatInput"] textarea {
  background: var(--surface) !important;
  color: var(--text) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
}
[data-testid="stChatInputContainer"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
}
[data-testid="stTextInput"] input {
  background: var(--surface) !important;
  color: var(--text) !important;
  border: 1px solid var(--border) !important;
}

/* ── Cards (PDF Library) ── */
.pdf-card {
  background: var(--surface) !important;
  border: 1px solid var(--border);
  border-left: 4px solid var(--accent);
  border-radius: 10px;
  padding: 10px 14px;
  margin-bottom: 8px;
}
.pdf-card-title {font-weight:700; font-size:14px; color:var(--text);}
.pdf-card-meta  {font-size:12px; color:var(--subtext);}

/* ── Pipeline step boxes ── */
.pipeline-step {
  background: var(--step-bg);
  border: 1px solid var(--step-border);
  border-radius: 10px;
  padding: 10px 8px;
  text-align: center;
  font-size: 13px;
  font-weight: 600;
  color: var(--text);
  min-height: 80px;
  display: flex; flex-direction: column; justify-content: center; align-items: center;
}
.pipeline-step.active {
  background: var(--step-active-bg);
  border-color: var(--accent-light);
  box-shadow: 0 0 12px rgba(192,57,43,0.4);
}
.pipeline-step .icon {font-size:22px; margin-bottom:4px;}
.pipeline-step .label {font-size:11px; color:var(--subtext); margin-top:2px;}
.pipeline-arrow {
  display:flex; align-items:center; justify-content:center;
  color: var(--accent-light); font-size:22px; font-weight:900;
}

/* ── Tags ── */
.topic-tag {
  display:inline-block;
  background: var(--tag-bg);
  color: var(--tag-fg);
  border-radius: 999px;
  padding: 2px 10px;
  font-size:12px;
  margin: 2px 2px;
}

/* ── Section headers ── */
.section-header {
  font-size:15px; font-weight:700; color:var(--subtext);
  text-transform:uppercase; letter-spacing:1px;
  margin-bottom:10px;
}

/* ── Expanders ── */
[data-testid="stExpander"] {
  background: var(--surface2) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar       {width:6px;}
::-webkit-scrollbar-track {background:transparent;}
::-webkit-scrollbar-thumb {background:var(--accent); border-radius:3px;}
</style>
"""

st.markdown(DARK_CSS if st.session_state.dark_mode else LIGHT_CSS, unsafe_allow_html=True)
st.markdown(COMMON_CSS, unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image(logo_path, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        if st.button("🆕 New Chat", use_container_width=True):
            sid = create_session(f"Chat {len(list_sessions()) + 1}")
            st.session_state.active_chat = sid
            st.rerun()
    with c2:
        theme_label = "☀️ Light" if st.session_state.dark_mode else "🌙 Dark"
        if st.button(theme_label, use_container_width=True):
            st.session_state.dark_mode = not st.session_state.dark_mode
            st.rerun()

    st.markdown("---")
    st.markdown("**💬 Chat History**")

    sessions = list_sessions()
    for sid, title in sessions:
        col1, col2, col3 = st.columns([6, 2, 2])
        with col1:
            if st.session_state.renaming_chat == sid:
                new_name = st.text_input("", title, key=f"rename_{sid}", label_visibility="collapsed")
                if new_name.strip() and st.button("✅", key=f"save_{sid}"):
                    rename_session(sid, new_name.strip())
                    st.session_state.renaming_chat = None
                    st.rerun()
            else:
                label = f"**{title}**" if sid == st.session_state.active_chat else title
                if st.button(label, key=f"title_{sid}", use_container_width=True):
                    st.session_state.active_chat = sid
                    st.rerun()
        with col2:
            if st.button("✏️", key=f"edit_{sid}", use_container_width=True):
                st.session_state.renaming_chat = sid
                st.rerun()
        with col3:
            if st.button("🗑️", key=f"del_{sid}", use_container_width=True):
                st.session_state["confirm_delete"] = sid
                st.rerun()

    if "confirm_delete" in st.session_state:
        sid_to_del = st.session_state["confirm_delete"]
        chat_title = next((t for s, t in list_sessions() if s == sid_to_del), "this chat")
        st.warning(f"Delete **{chat_title}**?")
        dc1, dc2 = st.columns(2)
        with dc1:
            if st.button("✅ Yes", use_container_width=True, key="yes_del"):
                delete_session(sid_to_del)
                st.session_state.pop("confirm_delete")
                remaining = list_sessions()
                st.session_state.active_chat = (
                    remaining[0][0] if remaining else create_session("Chat 1")
                )
                st.rerun()
        with dc2:
            if st.button("❌ No", use_container_width=True, key="no_del"):
                st.session_state.pop("confirm_delete")
                st.rerun()

    # ── Pipeline Trace (last query) ──────────────────────────────────────────
    if st.session_state.pipeline_trace:
        st.markdown("---")
        with st.expander("⚙️ Last Pipeline Trace", expanded=False):
            t = st.session_state.pipeline_trace
            st.markdown(
                f"**Query:** _{t.get('query', '')[:60]}_\n\n"
                f"- FAISS hits: **{t.get('faiss_hits', 0)}**\n"
                f"- After QuickSort: **{t.get('after_sort', 0)}**\n"
                f"- After CrossEncoder rerank: **{t.get('after_rerank', 0)}**\n"
                f"- After Knapsack filter: **{t.get('after_knapsack', 0)}**"
            )
            topics = t.get("related_topics", [])
            if topics:
                tags_html = " ".join(
                    f'<span class="topic-tag">{src}</span>' for src in topics
                )
                st.markdown(f"**Related topics (BFS):**<br>{tags_html}", unsafe_allow_html=True)

    st.markdown(
        '<div style="text-align:center;font-size:11px;margin-top:20px;'
        'opacity:0.6;border-top:1px solid rgba(255,255,255,0.2);padding-top:8px;">'
        '🎓 Chandigarh University — CU Hero</div>',
        unsafe_allow_html=True,
    )


# ── Main — 3 Tabs ──────────────────────────────────────────────────────────────
st.markdown(
    "<h1 style='text-align:center;color:#c0392b;font-weight:900;"
    "letter-spacing:2px;margin-bottom:0;'>CU HERO</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align:center;color:var(--subtext);font-size:14px;"
    "margin-top:2px;margin-bottom:16px;'>"
    "Your Personal Academic AI Assistant &mdash; Smarter, Faster, Stronger</p>",
    unsafe_allow_html=True,
)

tab_chat, tab_library, tab_howitworks = st.tabs(
    ["💬 Chat", "📚 PDF Library", "⚙️ How It Works"]
)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — CHAT
# ══════════════════════════════════════════════════════════════════════════════
with tab_chat:
    chat_id = st.session_state.active_chat

    # Render history
    history = get_messages_with_citations(chat_id)
    for role, content, citations in history:
        with st.chat_message(role):
            st.markdown(content)
            if role == "assistant" and citations:
                with st.expander("📎 Sources Used", expanded=False):
                    for cit in citations:
                        score = cit.get("rerank_score", cit.get("score", 0))
                        st.markdown(
                            f"- **{cit.get('source','?')}** &nbsp;·&nbsp; "
                            f"Page {cit.get('page','N/A')} &nbsp;·&nbsp; "
                            f"Score `{score:.3f}`"
                        )

    # Chat input
    if prompt := st.chat_input("Ask anything from your CU materials..."):
        with st.chat_message("user"):
            st.markdown(prompt)
        save_message(chat_id, "user", prompt)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Retrieving context..."):
                    chunks, trace = retrieve_chunks(prompt)
                    st.session_state.pipeline_trace = trace
                    st.session_state.last_chunks    = chunks

                # Streaming answer with cursor effect
                placeholder = st.empty()
                full_text = ""
                for token in generate_answer_stream(chunks, prompt):
                    full_text += token
                    placeholder.markdown(full_text + "▌")
                placeholder.markdown(full_text)

                # Citations
                citations = [
                    {
                        "source":       c.get("source", "?"),
                        "page":         c.get("page", "N/A"),
                        "rerank_score": c.get("rerank_score", 0.0),
                        "score":        c.get("score", 0.0),
                    }
                    for c in chunks
                ]
                if citations:
                    with st.expander("📎 Sources Used", expanded=False):
                        for cit in citations:
                            st.markdown(
                                f"- **{cit['source']}** &nbsp;·&nbsp; "
                                f"Page {cit['page']} &nbsp;·&nbsp; "
                                f"Score `{cit['rerank_score']:.3f}`"
                            )

                save_message_with_citations(chat_id, "assistant", full_text, citations)

            except FileNotFoundError:
                st.warning(
                    "No index found. Please go to **PDF Library** and click "
                    "**Re-Index All PDFs** first."
                )
            except ValueError as e:
                st.warning(str(e))
            except Exception as e:
                st.error(f"Error: {e}")


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — PDF LIBRARY
# ══════════════════════════════════════════════════════════════════════════════
with tab_library:
    indexed = list_indexed_sources()   # [(source_name, chunk_count)]
    total_chunks = sum(c for _, c in indexed)

    st.markdown(
        f"<div style='font-size:15px;color:var(--subtext);margin-bottom:14px;'>"
        f"📊 <b>{len(indexed)} PDFs</b> &nbsp;·&nbsp; <b>{total_chunks:,} chunks</b> indexed"
        f"</div>",
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([3, 2], gap="large")

    with left_col:
        st.markdown('<div class="section-header">Indexed PDFs</div>', unsafe_allow_html=True)

        if not indexed:
            st.info("No PDFs indexed yet. Upload one or click Re-Index.")
        else:
            for source_name, chunk_count in indexed:
                with st.container():
                    st.markdown(
                        f'<div class="pdf-card">'
                        f'<div class="pdf-card-title">📄 {source_name}</div>'
                        f'<div class="pdf-card-meta">{chunk_count} chunks indexed</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    if st.button(f"🗑️ Remove from index", key=f"rm_{source_name}"):
                        with st.spinner(f"Removing {source_name}..."):
                            delete_pdf_from_index(source_name)
                        st.success(f"Removed {source_name} from index.")
                        st.rerun()

        st.markdown("---")
        if st.button("🔄 Re-Index All PDFs", use_container_width=True):
            with st.spinner("Re-indexing all PDFs... this may take a minute ⏳"):
                reindex_all()
            st.success("All PDFs re-indexed!")
            st.rerun()

    with right_col:
        st.markdown('<div class="section-header">Upload New PDF</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Drag & drop or click to browse",
            type=["pdf"],
            label_visibility="collapsed",
        )
        if uploaded is not None:
            existing_names = [s for s, _ in indexed]
            save_path = os.path.join("data", "pdfs", uploaded.name)

            if uploaded.name in existing_names:
                st.warning(
                    f"**{uploaded.name}** is already indexed. "
                    "Remove it first if you want to replace it."
                )
            else:
                os.makedirs(os.path.join("data", "pdfs"), exist_ok=True)
                with open(save_path, "wb") as f:
                    f.write(uploaded.getbuffer())
                with st.spinner(f"Indexing {uploaded.name}..."):
                    count = index_single_pdf(save_path)
                st.success(f"Indexed **{uploaded.name}** — {count} chunks added.")
                st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — HOW IT WORKS
# ══════════════════════════════════════════════════════════════════════════════
with tab_howitworks:
    trace = st.session_state.pipeline_trace

    st.markdown(
        "<h3 style='color:var(--accent-light);margin-bottom:4px;'>RAG Pipeline</h3>"
        "<p style='color:var(--subtext);font-size:13px;margin-bottom:18px;'>"
        "Every query passes through these stages. Run a question in the Chat tab "
        "to see live scores below.</p>",
        unsafe_allow_html=True,
    )

    # ── Pipeline steps visual ────────────────────────────────────────────────
    STEPS = [
        ("🔤", "Query Encoding",    "Sentence Transformer\nall-MiniLM-L6-v2",   "Deep Learning"),
        ("🔍", "FAISS Search",      "IndexFlatL2\ntop-15 candidates",            "Approximate NN"),
        ("↕️", "QuickSort",          "Sort by L2 score\n(ascending)",             "Algorithm"),
        ("🧠", "CrossEncoder",       "ms-marco-MiniLM\nRerank → top-5",          "Transformer Reranker"),
        ("🎒", "Knapsack Filter",    "Token-budget\ncontext selection",           "DP Algorithm"),
        ("🌐", "BFS Discovery",      "Related source\nPDFs via BFS",             "Graph Algorithm"),
        ("✨", "Gemini Generation",  "Gemini 2.5 Flash\nStreamed answer",         "Gen AI (LLM)"),
    ]

    # Pair steps with arrows in groups of 4
    rows = [STEPS[:4], STEPS[4:]]
    for row in rows:
        cols = []
        for i, (icon, name, detail, tag) in enumerate(row):
            if i > 0:
                cols.append(None)   # arrow placeholder
            cols.append((icon, name, detail, tag))

        st_cols = st.columns([3 if c is not None else 1 for c in cols])
        for col, item in zip(st_cols, cols):
            with col:
                if item is None:
                    st.markdown(
                        '<div class="pipeline-arrow">→</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    icon, name, detail, tag = item
                    st.markdown(
                        f'<div class="pipeline-step">'
                        f'<div class="icon">{icon}</div>'
                        f'<div style="font-size:13px;font-weight:700;">{name}</div>'
                        f'<div class="label" style="white-space:pre-line;">{detail}</div>'
                        f'<div style="margin-top:6px;">'
                        f'<span class="topic-tag">{tag}</span></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
        st.markdown("<br>", unsafe_allow_html=True)

    # ── Last query result table ──────────────────────────────────────────────
    chunks = st.session_state.last_chunks
    if chunks:
        st.markdown("---")
        st.markdown(
            "<h4 style='color:var(--accent-light);'>Last Query — Retrieved Chunks</h4>",
            unsafe_allow_html=True,
        )
        rows_data = []
        for c in chunks:
            rows_data.append({
                "Source":        c.get("source", "?"),
                "Page":          c.get("page", "N/A"),
                "FAISS L2 ↓":   round(c.get("score", 0), 4),
                "Rerank Score ↑": round(c.get("rerank_score", 0), 4),
                "Text (preview)": c.get("text", "")[:120] + "…",
            })
        df = pd.DataFrame(rows_data)
        st.dataframe(df, use_container_width=True, hide_index=True)

        if trace:
            st.markdown("---")
            st.markdown(
                "<h4 style='color:var(--accent-light);'>Algorithm Breakdown</h4>",
                unsafe_allow_html=True,
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("FAISS hits",          trace.get("faiss_hits", 0))
            m2.metric("After QuickSort",      trace.get("after_sort", 0))
            m3.metric("After CrossEncoder",   trace.get("after_rerank", 0))
            m4.metric("After Knapsack",       trace.get("after_knapsack", 0))

            topics = trace.get("related_topics", [])
            if topics:
                tags_html = " ".join(
                    f'<span class="topic-tag">{t}</span>' for t in topics
                )
                st.markdown(
                    f"**BFS Related Topics:**<br>{tags_html}",
                    unsafe_allow_html=True,
                )
    else:
        st.info("Ask a question in the Chat tab to see live pipeline results here.")
