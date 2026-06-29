"""Central configuration for the Document Navigator RAG pipeline.

All tunable parameters live here so the pipeline, the evaluation/tuning sweep,
and the Streamlit app share a single source of truth.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
# Project root = the folder that contains this `src/` package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load environment variables from a local .env file (if present) so users can
# put OPENAI_API_KEY in `.env` instead of exporting it in every shell.
try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:  # python-dotenv is optional
    pass

PDF_DIR = PROJECT_ROOT / "pdfs"
EVAL_CSV = PROJECT_ROOT / "eval_set.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
CHROMA_DIR = PROJECT_ROOT / ".chroma"
REPORT_TEMPLATE = PROJECT_ROOT / "retrieval_report_template.md"
REPORT_OUT = PROJECT_ROOT / "retrieval_report.md"

# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # local sentence-transformers model
OPENAI_MODEL = "gpt-4o-mini"          # used only if OPENAI_API_KEY is set


@dataclass(frozen=True)
class RAGConfig:
    """Tunable parameters for a single pipeline configuration.

    Attributes:
        chunk_size: Target chunk length in tokens (whitespace tokens). The
            sample PDFs are short (~50-70 tokens each), so small chunk sizes are
            needed to split a document into several retrievable chunks.
        overlap: Number of tokens shared between consecutive chunks.
        top_k: Number of chunks returned by retrieval.
        alpha: Hybrid fusion weight. 1.0 = pure vector, 0.0 = pure BM25.
        fusion: Fusion strategy, either "weighted" or "rrf".
        score_threshold: Minimum absolute cosine similarity of the top hit. If
            the best chunk is less similar than this, the assistant
            clarifies/refuses instead of answering (weak-evidence handling).
    """

    # Defaults below are the best parameters found by the tuning sweep
    # (src/tune.py) on this corpus. With the two real research-paper PDFs acting
    # as topical distractors, an even hybrid blend (alpha=0.5) outperforms pure
    # vector search. See retrieval_report.md for the full comparison.
    chunk_size: int = 30
    overlap: int = 15
    top_k: int = 5
    alpha: float = 0.5
    fusion: str = "weighted"  # "weighted" | "rrf"
    score_threshold: float = 0.25

    def collection_name(self) -> str:
        """Stable Chroma collection name encoding the chunk parameters."""
        return f"docnav_cs{self.chunk_size}_ov{self.overlap}"

    def with_(self, **changes) -> "RAGConfig":
        """Return a copy with the given fields replaced."""
        return replace(self, **changes)


# Default configuration used by the app/notebook unless overridden.
DEFAULT_CONFIG = RAGConfig()


# --------------------------------------------------------------------------- #
# Tuning grid (Option C: configurable chunking + hybrid alpha, tuned in eval)
# --------------------------------------------------------------------------- #
@dataclass
class TuningGrid:
    # Small chunk sizes split the short sample PDFs into several chunks, which
    # makes both chunking and precision@k meaningful on this dataset.
    chunk_sizes: list[int] = field(default_factory=lambda: [30, 45, 60])
    overlaps: list[int] = field(default_factory=lambda: [5, 15])
    top_ks: list[int] = field(default_factory=lambda: [3, 5])
    alphas: list[float] = field(default_factory=lambda: [0.0, 0.3, 0.5, 0.7, 1.0])
    fusion: str = "weighted"


DEFAULT_GRID = TuningGrid()


# --------------------------------------------------------------------------- #
# OpenAI helpers
# --------------------------------------------------------------------------- #
def openai_api_key() -> str | None:
    """Return the OpenAI API key from the environment, if present."""
    return os.environ.get("OPENAI_API_KEY")


def llm_available() -> bool:
    """True when an OpenAI key is configured (enables answer synthesis)."""
    return bool(openai_api_key())
