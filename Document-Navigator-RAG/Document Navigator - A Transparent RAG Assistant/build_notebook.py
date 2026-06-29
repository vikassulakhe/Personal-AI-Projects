"""One-off builder for notebooks/document_navigator.ipynb.

Run from the project root:  python build_notebook.py
Generates an end-to-end walkthrough notebook that imports the `src` package.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text))


md(
    "# Document Navigator — A Transparent RAG Assistant\n"
    "\n"
    "End-to-end walkthrough of the pipeline:\n"
    "**ingestion → chunking → embedding/indexing → hybrid retrieval → grounded "
    "answer → evaluation & tuning**.\n"
    "\n"
    "Everything is local: embeddings use `sentence-transformers` "
    "(`all-MiniLM-L6-v2`), the vector store is Chroma, and retrieval is a hybrid "
    "of dense vectors + BM25. Answer synthesis uses OpenAI when `OPENAI_API_KEY` "
    "is set, otherwise a deterministic extractive fallback keeps the demo fully "
    "offline."
)

md("## 0. Setup\nMake the project package importable and import the modules.")
code(
    "import sys, os\n"
    "from pathlib import Path\n"
    "\n"
    "# Ensure the project root (which contains the `src/` package) is importable.\n"
    "ROOT = Path.cwd()\n"
    "if (ROOT / 'src').exists():\n"
    "    sys.path.insert(0, str(ROOT))\n"
    "elif (ROOT.parent / 'src').exists():\n"
    "    sys.path.insert(0, str(ROOT.parent))\n"
    "\n"
    "import pandas as pd\n"
    "from src import config\n"
    "from src.config import RAGConfig, DEFAULT_CONFIG, DEFAULT_GRID\n"
    "print('Default config:', DEFAULT_CONFIG)\n"
    "print('OpenAI available:', config.llm_available())"
)

md(
    "## 1. Ingestion\nExtract and clean per-page text from every PDF in `pdfs/`. "
    "Each record keeps its source `file` and `page` for citations."
)
code(
    "from src.ingest import ingest\n"
    "\n"
    "pages = ingest()\n"
    "print(f'Extracted {len(pages)} pages')\n"
    "pd.DataFrame(\n"
    "    [{'file': p.file, 'page': p.page, 'tokens': len(p.text.split()),\n"
    "      'preview': p.text[:70] + '…'} for p in pages]\n"
    ")"
)

md(
    "## 2. Chunking (configurable)\nThe sample PDFs are short (~50–70 tokens), so "
    "small chunks are used to split each document into several retrievable units. "
    "Every chunk has a stable `chunk_id = filename:page:idx`."
)
code(
    "from src.chunk import chunk_pages\n"
    "\n"
    "chunks = chunk_pages(pages, DEFAULT_CONFIG)\n"
    "print(f'{len(chunks)} chunks at chunk_size={DEFAULT_CONFIG.chunk_size}, "
    "overlap={DEFAULT_CONFIG.overlap}')\n"
    "pd.DataFrame(\n"
    "    [{'chunk_id': c.chunk_id, 'citation': c.citation, 'tokens': len(c.text.split()),\n"
    "      'text': c.text[:60] + '…'} for c in chunks[:8]]\n"
    ")"
)

md(
    "## 3. Embedding + indexing (Chroma)\nBuild a persistent Chroma collection. "
    "The collection name encodes the chunk parameters so multiple configurations "
    "can coexist during tuning."
)
code(
    "from src.index import build_index\n"
    "\n"
    "collection = build_index(DEFAULT_CONFIG, rebuild=True)\n"
    "print(f\"Collection '{collection.name}' has {collection.count()} chunks\")"
)

md(
    "## 4. Hybrid retrieval with traces\nRetrieve the top-k chunks for a query. "
    "The trace exposes the fused score and its normalised **vector** and **BM25** "
    "components, plus the absolute **cosine** similarity used for confidence."
)
code(
    "from src.retrieve import retrieve, trace_table\n"
    "\n"
    "q = 'What is the return window for most products?'\n"
    "hits = retrieve(q, DEFAULT_CONFIG)\n"
    "pd.DataFrame(trace_table(hits))"
)

md(
    "## 5. Grounded answer with citations\nAnswers are built from the full source "
    "pages of the top hits and always carry `[filename:page]` citations. Weak "
    "evidence triggers a refuse / clarify response."
)
code(
    "from src.generate import answer_question\n"
    "\n"
    "for q in [\n"
    "    'What is the return window for most products?',\n"
    "    'What does Precision@k measure?',\n"
    "    'What is the capital of France?',  # out of scope -> refuse\n"
    "]:\n"
    "    ans = answer_question(q, use_llm=False)\n"
    "    print(f'Q: {q}')\n"
    "    print(f'   confident={ans.confident} mode={ans.mode} "
    "top_cosine={ans.top_score:.3f}')\n"
    "    print('   ' + ans.text.replace(chr(10), ' '))\n"
    "    print()"
)

md(
    "## 6. Evaluation: precision@k\nScore retrieval against `eval_set.csv` "
    "(precision@1/3/5, MRR, hit@k, key-phrase match) and plot precision@k."
)
code(
    "from src.evaluate import evaluate_config, plot_precision_at_k\n"
    "\n"
    "results, summary = evaluate_config(DEFAULT_CONFIG, rebuild=False)\n"
    "summary"
)
code(
    "results[['id', 'gold_file', 'precision_at_1', 'precision_at_3', "
    "'precision_at_5', 'reciprocal_rank']]"
)
code(
    "from IPython.display import Image\n"
    "path = plot_precision_at_k(summary)\n"
    "Image(filename=str(path))"
)

md(
    "## 7. Tuning sweep (Option C)\nSweep chunk size, overlap, top_k and hybrid "
    "`alpha`; pick the best configuration by precision@k. (This builds several "
    "indexes — it takes a little while.)"
)
code(
    "from src.tune import run_sweep, best_config, save_results\n"
    "\n"
    "sweep = run_sweep()\n"
    "save_results(sweep)\n"
    "cols = ['chunk_size', 'overlap', 'top_k', 'alpha', 'precision@1', "
    "'precision@3', 'precision@5', 'mrr']\n"
    "sweep[cols].head(10)"
)
code(
    "best = best_config(sweep)\n"
    "print('Best configuration:', best)"
)

md(
    "## 8. Takeaways\n"
    "- The pipeline runs fully locally and is transparent end-to-end.\n"
    "- Small chunks split the tiny PDFs into multiple units, making precision@k "
    "meaningful and chunking a real tuning lever.\n"
    "- Hybrid retrieval (`alpha≈0.7`) matches pure-vector on headline precision "
    "while adding lexical robustness; pure vector marginally leads on "
    "precision@1 / MRR.\n"
    "- Low-confidence handling refuses out-of-scope questions using the absolute "
    "cosine similarity of the best chunk.\n"
    "- See `retrieval_report.md` for the full evaluation write-up."
)

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}

out = Path("notebooks") / "document_navigator.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, str(out))
print(f"Wrote {out}")
