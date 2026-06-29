# Document Navigator — A Transparent RAG Assistant

A local PDF question-answering system that not only answers, but **shows why**:
every answer comes with `[filename:page]` citations, a full **retrieval trace**
(top-k chunks, fused + component scores, chunk IDs), and **low-confidence
handling** that refuses or asks to clarify when evidence is weak. Retrieval
quality is measured with a small labelled set (**precision@k**, MRR).

Pipeline: **ingestion → chunking → embedding → hybrid retrieval → grounded
answer generation → evaluation**.

## Highlights
- **Local & offline-friendly:** embeddings via `sentence-transformers`
  (`all-MiniLM-L6-v2`); vector store is **Chroma**. No API key required to run.
- **Hybrid retrieval:** **BM25 + dense vector**, fused with a configurable
  weight `alpha` (or RRF) — every hit exposes its component scores.
- **Transparent traces:** rank, `chunk_id`, `file:page`, fused score, normalised
  vector/BM25 scores, and absolute cosine similarity.
- **Grounded answers with citations** in a consistent `[filename:page]` format.
- **Low-confidence handling:** refuses out-of-scope questions using the top
  chunk's absolute cosine similarity.
- **Configurable + tuned:** chunk size, overlap, top_k and `alpha` are swept by
  an evaluation harness (`src/tune.py`).
- **Optional LLM synthesis:** uses OpenAI `gpt-4o-mini` when `OPENAI_API_KEY` is
  set; otherwise a deterministic extractive answer is produced.

## Project structure
```
.
├── app.py                      # Streamlit demo UI
├── build_notebook.py           # regenerates the walkthrough notebook
├── requirements.txt
├── eval_set.csv                # 15 labelled questions + gold citations
├── retrieval_report.md         # evaluation write-up (precision@k, examples)
├── pdfs/                       # source PDFs (indexed corpus)
├── notebooks/
│   └── document_navigator.ipynb   # end-to-end walkthrough
├── reports/                    # precision_at_k.png, tuning_results.csv
└── src/
    ├── config.py               # paths, models, tunable RAGConfig + grid
    ├── ingest.py               # PDF text extraction + cleaning
    ├── chunk.py                # configurable chunking with overlap
    ├── index.py                # Chroma index + local embeddings
    ├── retrieve.py             # hybrid BM25 + vector retrieval + traces
    ├── generate.py             # grounded answers, citations, refusal
    ├── evaluate.py             # precision@k / MRR + plot
    └── tune.py                 # parameter sweep (Option C)
```

## Setup
Requires **Python 3.13**.

```bash
cd "Document Navigator - A Transparent RAG Assistant"
python3.13 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Optional — enable LLM answer synthesis with your OpenAI key. Pick **one**:

**A) `.env` file (recommended)** — create a file named `.env` in this folder:
```bash
cp .env.example .env
# then edit .env and set:  OPENAI_API_KEY=sk-...
```
The app loads it automatically (`.env` is gitignored, so your key stays private).

**B) Environment variable** — export it in your shell:
```bash
export OPENAI_API_KEY="sk-..."       # Windows PowerShell: $env:OPENAI_API_KEY="sk-..."
```

If no key is found, the system automatically uses the deterministic extractive
fallback — everything still runs fully offline.

## Quick start

### 1. Build the index
```bash
python -m src.index            # builds the Chroma collection for the default config
```

### 2. Run the demo app
```bash
streamlit run app.py
```
Ask a question, read the cited answer, and expand the retrieval trace. The
sidebar sliders let you change `chunk_size`, `overlap`, `top_k`, hybrid `alpha`,
fusion mode, and the confidence threshold live.

### 3. Run the notebook walkthrough
```bash
jupyter notebook notebooks/document_navigator.ipynb
# or regenerate it from scratch:
python build_notebook.py
```

### 4. Evaluate retrieval
```bash
python -m src.evaluate         # prints precision@k/MRR, writes reports/precision_at_k.png
```

### 5. Re-run the tuning sweep
```bash
python -m src.tune             # writes reports/tuning_results.csv and prints the best config
```

## Rebuilding the index from scratch
The Chroma store lives in `.chroma/`. To force a clean rebuild (e.g. after
changing the PDFs):
```bash
rm -rf .chroma
python -m src.index
```

## Programmatic use
```python
from src.generate import answer_question

ans = answer_question("What is the return window for most products?")
print(ans.text)          # answer + "Sources: [policy_shipping_returns.pdf:1]"
print(ans.confident)     # False => refused / asked to clarify
for h in ans.hits:       # retrieval trace
    print(h.rank, h.source, h.score, h.vector_score, h.bm25_score)
```

## The corpus
The indexed `pdfs/` folder contains the 10 synthetic labelled guides/policies
plus two real RAG/retrieval research papers (`NLP-Tasks.pdf`, `Retrieval.pdf`)
that serve as realistic distractors. `eval_set.csv` provides gold citations for
the 10 synthetic documents; see `retrieval_report.md` for how the distractors
affect precision and which configuration was chosen.

## Configuration & tuning
All tunable parameters live in `src/config.py` (`RAGConfig`, `TuningGrid`). The
tuned defaults on this corpus are `chunk_size=30, overlap=15, top_k=5,
alpha=0.5, fusion="weighted"`. See `retrieval_report.md` for the full sweep and
the BM25-vs-vector-vs-hybrid comparison.
