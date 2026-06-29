"""Lightweight retrieval + answer evaluation.

Metrics
-------
* **precision@k** — fraction of the top-k retrieved chunks whose source *file*
  matches the gold citation file. (All gold citations in this data pack point at
  a file on page 1.)
* **hit@k** — whether the gold file appears anywhere in the top-k (a softer,
  per-question signal also useful for averaging).
* **answer key-phrase match** — whether the gold key phrase appears in the
  retrieved context (a cheap proxy for answerability).

A precision@k bar chart is saved to ``reports/precision_at_k.png``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import config
from .config import RAGConfig
from .index import build_index
from .retrieve import retrieve


@dataclass
class QuestionResult:
    """Per-question evaluation outcome."""

    id: str
    question: str
    gold_file: str
    retrieved_files: list[str]
    precision_at_1: float
    precision_at_3: float
    precision_at_5: float
    reciprocal_rank: float
    hit_at_3: bool
    hit_at_5: bool
    key_phrase_found: bool


def _gold_file(gold_citation: str) -> str:
    """Extract the filename from a ``file.pdf:page`` gold citation."""
    return gold_citation.split(":", 1)[0].strip()


def load_eval_set(path: Path | None = None) -> pd.DataFrame:
    """Load the evaluation CSV."""
    path = path or config.EVAL_CSV
    return pd.read_csv(path)


def evaluate_config(
    cfg: RAGConfig,
    eval_df: pd.DataFrame | None = None,
    rebuild: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Evaluate a single configuration over the eval set.

    Returns:
        A per-question results DataFrame and a summary dict with mean
        precision@3, precision@5, hit rates, and key-phrase match rate.
    """
    eval_df = load_eval_set() if eval_df is None else eval_df
    build_index(cfg, rebuild=rebuild)

    rows: list[QuestionResult] = []
    for _, r in eval_df.iterrows():
        gold = _gold_file(r["gold_citation"])
        hits = retrieve(r["question"], cfg, top_k=max(5, cfg.top_k))
        files = [h.file for h in hits]

        top1, top3, top5 = files[:1], files[:3], files[:5]
        p1 = sum(f == gold for f in top1) / 1 if top1 else 0.0
        p3 = sum(f == gold for f in top3) / 3 if top3 else 0.0
        p5 = sum(f == gold for f in top5) / 5 if top5 else 0.0

        # Reciprocal rank of the first chunk whose file matches the gold file.
        rr = 0.0
        for rank, f in enumerate(files, start=1):
            if f == gold:
                rr = 1.0 / rank
                break

        phrase = str(r.get("gold_key_phrase", "") or "").lower()
        context = " ".join(h.text.lower() for h in hits[:5])
        key_found = bool(phrase) and phrase in context

        rows.append(
            QuestionResult(
                id=r["id"],
                question=r["question"],
                gold_file=gold,
                retrieved_files=top5,
                precision_at_1=p1,
                precision_at_3=p3,
                precision_at_5=p5,
                reciprocal_rank=rr,
                hit_at_3=gold in top3,
                hit_at_5=gold in top5,
                key_phrase_found=key_found,
            )
        )

    results = pd.DataFrame([r.__dict__ for r in rows])
    summary = {
        "chunk_size": cfg.chunk_size,
        "overlap": cfg.overlap,
        "top_k": cfg.top_k,
        "alpha": cfg.alpha,
        "fusion": cfg.fusion,
        "precision@1": round(results["precision_at_1"].mean(), 4),
        "precision@3": round(results["precision_at_3"].mean(), 4),
        "precision@5": round(results["precision_at_5"].mean(), 4),
        "mrr": round(results["reciprocal_rank"].mean(), 4),
        "hit@3": round(results["hit_at_3"].mean(), 4),
        "hit@5": round(results["hit_at_5"].mean(), 4),
        "key_phrase_rate": round(results["key_phrase_found"].mean(), 4),
    }
    return results, summary


def plot_precision_at_k(summary: dict, out_path: Path | None = None) -> Path:
    """Save a bar chart of precision@3 and precision@5 for a config."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = out_path or (config.REPORTS_DIR / "precision_at_k.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ks = ["precision@1", "precision@3", "precision@5"]
    values = [summary[k] for k in ks]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(ks, values, color=["#C44E52", "#4C72B0", "#55A868"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Precision")
    ax.set_title(
        f"Precision@k  (cs={summary['chunk_size']}, ov={summary['overlap']}, "
        f"alpha={summary['alpha']}, top_k={summary['top_k']}, MRR={summary['mrr']})"
    )
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    results, summary = evaluate_config(config.DEFAULT_CONFIG, rebuild=True)
    print("Per-question results:")
    print(
        results[
            ["id", "gold_file", "precision_at_1", "precision_at_3", "precision_at_5", "reciprocal_rank"]
        ].to_string(index=False)
    )
    print("\nSummary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    path = plot_precision_at_k(summary)
    print(f"\nSaved plot to {path}")
