"""Streamlit demo for the Document Navigator transparent RAG assistant.

Run with:

    streamlit run app.py

Features
--------
* Ask a question over the indexed PDFs.
* See a grounded answer with ``[filename:page]`` citations.
* Inspect the full **retrieval trace** (rank, chunk id, source, fused + component
  scores) so the behaviour is debuggable.
* A low-confidence banner appears when the assistant refuses / asks to clarify.
* Sidebar sliders expose the hybrid ``alpha`` and ``top_k`` so you can watch BM25
  vs vector influence the ranking live.
"""
from __future__ import annotations

import os

# Speed up startup: skip the Hugging Face hub network round-trip (the embedding
# model is already cached locally) and silence telemetry / tokenizer threads.
# These must be set *before* sentence-transformers / transformers are imported.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pandas as pd
import streamlit as st

# Only the lightweight config module is imported eagerly. The heavy pipeline
# imports (chromadb + sentence-transformers) are deferred until a question is
# actually asked, so the page header and sidebar render instantly.
from src import config
from src.config import RAGConfig

st.set_page_config(
    page_title="Document Navigator",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <style>
      /* tighten the top padding */
      .block-container { padding-top: 2.2rem; padding-bottom: 3rem; }

      /* hero header */
      .dn-hero {
        background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%);
        padding: 1.6rem 1.8rem;
        border-radius: 18px;
        color: #ffffff;
        box-shadow: 0 10px 30px rgba(79, 70, 229, 0.25);
        margin-bottom: 1.4rem;
      }
      .dn-hero h1 { color: #fff; font-size: 1.9rem; margin: 0 0 .35rem 0; }
      .dn-hero p  { color: #eef0ff; font-size: 1rem; margin: 0; opacity: .95; }

      /* answer card */
      .dn-card {
        background: #ffffff;
        border: 1px solid #ececf3;
        border-left: 5px solid #4f46e5;
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        box-shadow: 0 4px 18px rgba(20, 20, 60, 0.06);
        margin-bottom: .6rem;
      }
      .dn-card.refuse { border-left-color: #f59e0b; }
      .dn-card h4 { margin: 0 0 .5rem 0; font-size: 1.05rem; color: #4f46e5; }
      .dn-card.refuse h4 { color: #b45309; }

      /* citation pills */
      .dn-pill {
        display: inline-block;
        background: #eef0ff;
        color: #4338ca;
        border: 1px solid #d9dcff;
        padding: .15rem .6rem;
        border-radius: 999px;
        font-size: .8rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        margin: .15rem .25rem .15rem 0;
      }

      /* example chips: make the buttons feel lighter */
      div[data-testid="stHorizontalBlock"] button {
        border-radius: 999px !important;
        font-size: .82rem !important;
      }

      /* metric tweaks */
      div[data-testid="stMetric"] {
        background: #f7f8fc;
        border: 1px solid #ececf3;
        border-radius: 12px;
        padding: .6rem .9rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Building / loading the vector index…")
def _ensure_index(chunk_size: int, overlap: int) -> int:
    """Build (or load) the index for a chunk configuration; return chunk count."""
    from src.index import build_index  # deferred heavy import

    cfg = RAGConfig(chunk_size=chunk_size, overlap=overlap)
    collection = build_index(cfg)
    return collection.count()


st.markdown(
    """
    <div class="dn-hero">
      <h1>📄 Document Navigator</h1>
      <p>A transparent RAG assistant — local PDF answers with retrieval traces,
      citations, and low-confidence handling.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Sidebar controls
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Retrieval settings")
    default = config.DEFAULT_CONFIG
    chunk_size = st.select_slider(
        "Chunk size (tokens)", options=[30, 45, 60, 120, 200], value=default.chunk_size
    )
    overlap = st.select_slider(
        "Chunk overlap (tokens)", options=[5, 15, 30], value=default.overlap
    )
    top_k = st.slider("top_k", min_value=1, max_value=8, value=default.top_k)
    alpha = st.slider(
        "Hybrid alpha (0 = BM25 only, 1 = vector only)",
        min_value=0.0,
        max_value=1.0,
        value=default.alpha,
        step=0.1,
    )
    fusion = st.selectbox("Fusion", options=["weighted", "rrf"], index=0)
    threshold = st.slider(
        "Confidence threshold (cosine)",
        min_value=0.0,
        max_value=0.6,
        value=default.score_threshold,
        step=0.01,
        help="If the best chunk's cosine similarity is below this, the assistant "
        "refuses / asks to clarify.",
    )

    st.divider()
    llm_on = st.toggle(
        "Use OpenAI for synthesis",
        value=config.llm_available(),
        help="Requires OPENAI_API_KEY. When off (or no key), a deterministic "
        "extractive answer is used.",
    )
    if llm_on and not config.llm_available():
        st.warning("OPENAI_API_KEY not set — falling back to extractive answers.")

    n_chunks = _ensure_index(chunk_size, overlap)
    st.success(f"Index ready: {n_chunks} chunks (cs={chunk_size}, ov={overlap}).")

cfg = RAGConfig(
    chunk_size=chunk_size,
    overlap=overlap,
    top_k=top_k,
    alpha=alpha,
    fusion=fusion,
    score_threshold=threshold,
)

# --------------------------------------------------------------------------- #
# Question input
# --------------------------------------------------------------------------- #
st.subheader("Ask a question")
st.caption("Pick an example or type your own, then press **Enter** or click **Ask**.")
examples = [
    "What is the return window for most products?",
    "Name two accepted payment methods.",
    "What is hybrid retrieval?",
    "What does Precision@k measure?",
    "What should you do if evidence is weak?",
]
cols = st.columns(len(examples))
clicked = None
for c, ex in zip(cols, examples):
    if c.button(ex, width="stretch"):
        clicked = ex

# Clicking an example fills the box (set before the widget is created so the
# update is allowed) and triggers generation immediately.
if clicked:
    st.session_state["question"] = clicked

# A form lets the user press Enter in the text box to submit (not just click).
with st.form("ask_form", clear_on_submit=False):
    fcol, bcol = st.columns([6, 1])
    with fcol:
        question = st.text_input(
            "Your question",
            key="question",
            placeholder="Type a question about the PDFs…",
            label_visibility="collapsed",
        )
    with bcol:
        ask = st.form_submit_button("Ask ▶", type="primary", width="stretch")

run = ask or (clicked is not None)
if run and question.strip():
    from src.generate import answer_question  # deferred heavy imports
    from src.retrieve import trace_table

    with st.spinner("Retrieving and answering…"):
        ans = answer_question(question, cfg=cfg, use_llm=llm_on)

    # ---- Top-line metrics ----------------------------------------------- #
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Confidence", "✅ High" if ans.confident else "⚠️ Low")
    m2.metric("Best cosine", f"{ans.top_score:.3f}")
    m3.metric("Sources used", len(ans.citations))
    m4.metric("Mode", ans.mode)

    # ---- Answer / confidence -------------------------------------------- #
    if not ans.confident:
        st.markdown(
            f"""
            <div class="dn-card refuse">
              <h4>⚠️ Low confidence — clarifying / refusing</h4>
              <div>{ans.text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            f"Best cosine similarity {ans.top_score:.3f} is below the "
            f"threshold {cfg.score_threshold:.2f}."
        )
    else:
        pills = "".join(f'<span class="dn-pill">{c}</span>' for c in ans.citations)
        st.markdown(
            f"""
            <div class="dn-card">
              <h4>💡 Answer</h4>
              <div>{ans.text}</div>
              <div style="margin-top:.7rem">{pills}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            f"mode={ans.mode} · best cosine {ans.top_score:.3f} · "
            f"alpha={cfg.alpha} · fusion={cfg.fusion}"
        )

    # ---- Retrieval trace ------------------------------------------------- #
    st.markdown("### 🔍 Retrieval trace")
    st.caption(
        "Top-k chunks with fused score and the normalised vector / BM25 "
        "components, plus the absolute cosine similarity used for confidence."
    )
    trace_df = pd.DataFrame(trace_table(ans.hits))
    _score_cols = [
        col for col in ("fused", "vector", "bm25", "cosine") if col in trace_df.columns
    ]
    col_config = {
        col: st.column_config.ProgressColumn(
            col, min_value=0.0, max_value=1.0, format="%.3f"
        )
        for col in _score_cols
    }
    st.dataframe(
        trace_df,
        width="stretch",
        hide_index=True,
        column_config=col_config,
    )

    with st.expander("📄 Show full chunk text for each hit"):
        for h in ans.hits:
            st.markdown(f"**#{h.rank} · {h.source}** · `{h.chunk_id}`")
            st.write(h.text)
            st.divider()
elif run:
    st.info("Please enter a question.")
