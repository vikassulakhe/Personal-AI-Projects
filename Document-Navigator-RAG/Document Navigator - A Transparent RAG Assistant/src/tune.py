"""Tuning sweep over the chunking + hybrid-retrieval grid (Option C).

For every combination of ``chunk_size`` x ``overlap`` (which determines the
index) and ``top_k`` x ``alpha`` (which determine retrieval), we evaluate
precision@k on the eval set and collect the results into one table. The best
configuration by precision@5 (tie-broken by precision@3) is reported and saved
to ``reports/tuning_results.csv``.

Indexes are built once per (chunk_size, overlap) pair and reused across the
``top_k`` / ``alpha`` settings to keep the sweep fast.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config
from .config import DEFAULT_GRID, RAGConfig, TuningGrid
from .evaluate import evaluate_config, load_eval_set


def run_sweep(grid: TuningGrid | None = None, rebuild: bool = True) -> pd.DataFrame:
    """Run the full tuning sweep and return a results DataFrame.

    Args:
        grid: The parameter grid. Defaults to :data:`config.DEFAULT_GRID`.
        rebuild: Rebuild each index the first time its chunk params are seen.

    Returns:
        One row per evaluated configuration, sorted best-first by precision@5.
    """
    grid = grid or DEFAULT_GRID
    eval_df = load_eval_set()
    built: set[tuple[int, int]] = set()
    summaries: list[dict] = []

    for chunk_size in grid.chunk_sizes:
        for overlap in grid.overlaps:
            if overlap >= chunk_size:
                continue  # invalid: overlap must be smaller than chunk size
            key = (chunk_size, overlap)
            first_time = key not in built
            for top_k in grid.top_ks:
                for alpha in grid.alphas:
                    cfg = RAGConfig(
                        chunk_size=chunk_size,
                        overlap=overlap,
                        top_k=top_k,
                        alpha=alpha,
                        fusion=grid.fusion,
                    )
                    # Only (re)build the index the first time we touch this
                    # (chunk_size, overlap) pair.
                    do_build = rebuild and first_time
                    _, summary = evaluate_config(cfg, eval_df=eval_df, rebuild=do_build)
                    summaries.append(summary)
                    first_time = False
            built.add(key)

    df = pd.DataFrame(summaries)
    df = df.sort_values(
        by=["precision@5", "precision@3", "mrr", "precision@1"], ascending=False
    ).reset_index(drop=True)
    return df


def best_config(df: pd.DataFrame) -> RAGConfig:
    """Return the best :class:`RAGConfig` from a sweep results table."""
    top = df.iloc[0]
    return RAGConfig(
        chunk_size=int(top["chunk_size"]),
        overlap=int(top["overlap"]),
        top_k=int(top["top_k"]),
        alpha=float(top["alpha"]),
        fusion=str(top["fusion"]),
    )


def save_results(df: pd.DataFrame, out_path: Path | None = None) -> Path:
    """Persist the sweep results to CSV."""
    out_path = out_path or (config.REPORTS_DIR / "tuning_results.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path


if __name__ == "__main__":
    results = run_sweep()
    path = save_results(results)
    print(f"Evaluated {len(results)} configurations. Saved to {path}\n")
    print("Top 10 configurations by precision@5:")
    cols = ["chunk_size", "overlap", "top_k", "alpha", "precision@1", "precision@3", "precision@5", "mrr"]
    print(results[cols].head(10).to_string(index=False))
    best = best_config(results)
    print(f"\nBest config: {best}")
