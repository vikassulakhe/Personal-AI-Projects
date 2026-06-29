---
marp: true
theme: default
paginate: true
title: Document Navigator — A Transparent RAG Assistant
---

<!--
Render this deck with Marp (https://marp.app):
  - VS Code: install the "Marp for VS Code" extension, open this file, "Export slide deck…"
  - CLI: npx @marp-team/marp-cli slides.md --pdf
-->

# Document Navigator
## A Transparent RAG Assistant

Local PDF question answering that doesn't just answer — it **shows why**:
retrieval traces · `[filename:page]` citations · precision@k evaluation

<br>

*Capstone Project — Text-RAG over PDFs*

---

# The Problem

- RAG systems are often **black boxes**: an answer appears, but *why?*
- Hard to trust, hard to debug:
  - Which document did the answer come from?
  - Was the evidence actually relevant?
  - What happens when the answer **isn't** in the documents?
- **Goal:** a local PDF Q&A system that is **correct *and* transparent**,
  with a measurable retrieval quality story.

---

# Approach

A classic **Text-RAG** pipeline, instrumented for transparency:

**ingestion → chunking → embedding → hybrid retrieval → grounded answer → evaluation**

- Local & offline-friendly: `sentence-transformers` + **Chroma**
- **Hybrid retrieval** (BM25 + dense vector) with exposed component scores
- Answers always carry **`[filename:page]` citations**
- **Refuses / clarifies** when evidence is weak
- Configurable knobs **tuned on a labelled eval set**

---

# Architecture

```
PDFs ─► ingest ─► chunk(size, overlap) ─► embed ─► Chroma index
                                                       │
                          ┌──── dense vector search ───┤
 query ─► hybrid retrieve ┤                            │ fuse(alpha)
                          └──── BM25 lexical search ───┘
                                   │
                       top-k hits + retrieval trace
                                   │
              grounded answer  +  [file:page] citations
                                   │
                 low-confidence?  ─► clarify / refuse
```

- `src/`: `ingest · chunk · index · retrieve · generate · evaluate · tune`
- Single source of truth for all parameters in `src/config.py` (`RAGConfig`)

---

# Retrieval Traces (debuggability)

Every hit is fully inspectable — no black box:

| rank | chunk_id | source | fused | vector | bm25 | cosine |
|---|---|---|---|---|---|---|
| 1 | policy_shipping_returns.pdf:1:2 | policy_shipping_returns.pdf:1 | 1.00 | 1.00 | 1.00 | 0.76 |
| 2 | guide_rag_basics.pdf:1:0 | guide_rag_basics.pdf:1 | 0.41 | 0.55 | 0.27 | 0.38 |

- **fused** = `alpha·vector + (1-alpha)·bm25` (normalised)
- **cosine** = absolute similarity → used for the confidence gate
- Surfaced in the notebook **and** live in the Streamlit app

---

# Grounded Answers with Citations

Consistent `[filename:page]` format, built from the **full source pages**
of the top hits:

> **Q:** How long do refunds typically take after quality check?
> **A:** Refunds are processed within 3–7 business days after quality check.
> `[policy_shipping_returns.pdf:1]`

- LLM synthesis (OpenAI `gpt-4o-mini`) when `OPENAI_API_KEY` is set
- Deterministic **extractive fallback** keeps it fully offline
- **Citations are parsed from the answer itself** — we report only what the
  answer actually cites, not every retrieved chunk

---

# Low-Confidence Handling

Refuse / clarify instead of hallucinating, gated on the top chunk's
**absolute cosine similarity** (threshold 0.25):

| Question | Top cosine | Behaviour |
|---|---|---|
| "What is the return window for most products?" | 0.43 | ✅ Answer + citation |
| "How do I file my taxes in another country?" | 0.11 | ⚠️ Refuse / clarify |
| "What is the capital of France?" | 0.11 | ⚠️ Refuse / clarify |

> A min-max-normalised fused score always peaks at ~1.0 — so confidence must
> use the **raw** cosine, a subtle but important design fix.

---

# Demo Flow (Streamlit)

1. Type a question and **press Enter** (or click an **example** to run instantly)
2. Read the **cited answer** + confidence badge
3. Expand the **retrieval trace** table (fused / vector / BM25 / cosine)
4. Slide `alpha`, `top_k`, chunk size, threshold — watch ranking change live

- OpenAI key loaded automatically from a local **`.env`** file (gitignored);
  a sidebar toggle switches LLM ↔ offline extractive answers

`streamlit run app.py`

---

# Evaluation Setup

- **Labelled set:** `eval_set.csv` — 15 questions with gold `[file:page]` + key phrase
- **Corpus:** 12 PDFs
  - 10 synthetic 1-page guides/policies (labelled)
  - 2 real research papers as **distractors**: *RAG (Lewis et al.)*, *DPR (Karpukhin et al.)*
- **Metrics:** precision@1/3/5, MRR, hit@k, key-phrase match
- **Tuned (Option C):** 60-config sweep over chunk size × overlap × top_k × `alpha`

---

# Evaluation Results

**Best config:** `chunk_size=30, overlap=15, top_k=5, alpha=0.5` (hybrid)

| Metric | Score |
|---|---|
| precision@1 | 0.80 |
| precision@3 | 0.64 |
| precision@5 | 0.48 |
| MRR | 0.89 |
| hit@3 / hit@5 | 1.00 / 1.00 |
| key-phrase match | 0.93 |

![w:520](reports/precision_at_k.png)

---

# Why Hybrid? (BM25 vs Vector vs Hybrid)

Holding chunking fixed at 30 / 15:

| alpha | mode | p@1 | p@3 | p@5 | MRR |
|---|---|---|---|---|---|
| 0.0 | BM25 only | 0.60 | 0.47 | 0.31 | 0.71 |
| **0.5** | **hybrid ✅** | 0.80 | **0.64** | **0.48** | 0.89 |
| 1.0 | vector only | 0.87 | 0.56 | 0.44 | 0.90 |

- BM25 alone misses paraphrases; vector alone slips at k=3/5 amid distractors
- **Hybrid wins precision@3/@5** — semantic recall + lexical precision

---

# Failure Cases + Improvements

- **Q10 "What is hybrid retrieval?"** → top-1 is the real **RAG paper**, not the
  one-line guide. Topical distractor outranks a terse synthetic doc.
- **Q06 / Q09** → overlapping vocabulary across guides demotes the gold to rank 2–3.

**What helped / next:**
- Smaller chunks + hybrid fusion already pulled gold into top-3 (hit@3 = 1.0)
- ➕ Cross-encoder **re-ranker** to fix top-1 ordering
- ➕ Gold questions for the research papers; query expansion / RRF fusion

---

# Engineering & Reproducibility

- Clean modular `src/` package; all knobs in one `RAGConfig`
- One-command rebuild: `rm -rf .chroma && python -m src.index`
- `python -m src.evaluate` · `python -m src.tune` · `streamlit run app.py`
- Executable notebook (`notebooks/document_navigator.ipynb`)
- README + filled `retrieval_report.md` + saved plot & sweep CSV
- Python 3.13, deterministic offline path; optional OpenAI synthesis via `.env`

---

# Next Steps

- Cross-encoder re-ranking over top-k for sharper precision@1
- Expand `eval_set.csv` to cover the research papers
- Multi-page / multi-citation answers; per-claim citation checking
- Query expansion and RRF fusion experiments
- Package as a reusable CLI / service

<br>

## Thank you — questions?
