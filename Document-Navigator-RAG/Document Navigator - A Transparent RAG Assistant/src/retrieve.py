"""Hybrid retrieval (BM25 + dense vector) with transparent retrieval traces.

For each query we retrieve candidates from two retrievers:

* **Dense vector** search over the Chroma collection (semantic similarity).
* **BM25** lexical search over the same chunks (exact-term matching).

Both score lists are min-max normalised to ``[0, 1]`` and fused, either by a
weighted sum controlled by ``alpha`` (``alpha`` = weight on the vector score) or
by Reciprocal Rank Fusion. Every returned hit carries its component scores so the
fusion is fully debuggable.
"""
from __future__ import annotations

import functools
import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from .chunk import Chunk
from .config import RAGConfig
from .index import get_chunks, load_index


@dataclass(frozen=True)
class RetrievalHit:
    """A single retrieved chunk with fused and component scores."""

    rank: int
    chunk_id: str
    file: str
    page: int
    score: float          # fused score (normalised, for ranking/display)
    vector_score: float   # normalised dense score
    bm25_score: float     # normalised lexical score
    raw_vector_score: float  # absolute cosine similarity in [-1, 1] (confidence)
    text: str

    @property
    def source(self) -> str:
        """Human-readable ``file:page`` source."""
        return f"{self.file}:{self.page}"

    @property
    def citation(self) -> str:
        """Citation token in ``[filename:page]`` format."""
        return f"[{self.file}:{self.page}]"

    def snippet(self, width: int = 160) -> str:
        """Short preview of the chunk text."""
        return self.text[:width] + ("…" if len(self.text) > width else "")


def _tokenize(text: str) -> list[str]:
    """Lowercase word tokenisation for BM25."""
    return re.findall(r"\w+", text.lower())


def _minmax(scores: dict[str, float]) -> dict[str, float]:
    """Min-max normalise a mapping of id -> score into ``[0, 1]``."""
    if not scores:
        return {}
    values = list(scores.values())
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return {k: 1.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


@functools.lru_cache(maxsize=8)
def _bm25_for(cfg: RAGConfig) -> tuple[BM25Okapi, tuple[Chunk, ...]]:
    """Build (and cache) a BM25 index for the given configuration."""
    chunks = tuple(get_chunks(cfg))
    corpus = [_tokenize(c.text) for c in chunks]
    return BM25Okapi(corpus), chunks


def retrieve(query: str, cfg: RAGConfig, top_k: int | None = None) -> list[RetrievalHit]:
    """Run hybrid retrieval and return ranked hits with traces.

    Args:
        query: Natural-language query.
        cfg: Pipeline configuration (chunking, alpha, fusion, top_k).
        top_k: Override for ``cfg.top_k``.

    Returns:
        Hits ordered by descending fused score, length <= ``top_k``.
    """
    k = top_k or cfg.top_k
    # Pull a wider candidate pool than k so fusion can re-rank meaningfully.
    pool = max(k * 4, 20)

    # ---- Dense vector retrieval (Chroma, cosine distance) ----------------- #
    collection = load_index(cfg)
    n_docs = collection.count()
    res = collection.query(query_texts=[query], n_results=min(pool, n_docs))
    vec_raw: dict[str, float] = {}
    meta: dict[str, dict] = {}
    docs: dict[str, str] = {}
    ids = res["ids"][0]
    distances = res["distances"][0]
    metadatas = res["metadatas"][0]
    documents = res["documents"][0]
    for cid, dist, md, doc in zip(ids, distances, metadatas, documents):
        # Cosine distance -> similarity.
        vec_raw[cid] = 1.0 - float(dist)
        meta[cid] = md
        docs[cid] = doc

    # ---- BM25 lexical retrieval ------------------------------------------ #
    bm25, chunks = _bm25_for(cfg)
    bm25_scores = bm25.get_scores(_tokenize(query))
    chunk_by_id = {c.chunk_id: c for c in chunks}
    # Keep the top lexical candidates.
    ranked = sorted(
        zip((c.chunk_id for c in chunks), bm25_scores),
        key=lambda x: x[1],
        reverse=True,
    )[:pool]
    bm25_raw: dict[str, float] = {cid: float(s) for cid, s in ranked}
    for cid in bm25_raw:
        if cid not in meta:
            c = chunk_by_id[cid]
            meta[cid] = {"file": c.file, "page": c.page, "index": c.index}
            docs[cid] = c.text

    vec_norm = _minmax(vec_raw)
    bm25_norm = _minmax(bm25_raw)

    # ---- Fusion ----------------------------------------------------------- #
    candidate_ids = set(vec_norm) | set(bm25_norm)
    fused: dict[str, float] = {}
    if cfg.fusion == "rrf":
        fused = _rrf(vec_raw, bm25_raw, candidate_ids)
    else:  # weighted
        for cid in candidate_ids:
            v = vec_norm.get(cid, 0.0)
            b = bm25_norm.get(cid, 0.0)
            fused[cid] = cfg.alpha * v + (1.0 - cfg.alpha) * b

    ordered = sorted(candidate_ids, key=lambda c: fused[c], reverse=True)[:k]

    hits: list[RetrievalHit] = []
    for rank, cid in enumerate(ordered, start=1):
        md = meta[cid]
        hits.append(
            RetrievalHit(
                rank=rank,
                chunk_id=cid,
                file=md["file"],
                page=int(md["page"]),
                score=round(fused[cid], 4),
                vector_score=round(vec_norm.get(cid, 0.0), 4),
                bm25_score=round(bm25_norm.get(cid, 0.0), 4),
                raw_vector_score=round(vec_raw.get(cid, 0.0), 4),
                text=docs[cid],
            )
        )
    return hits


def _rrf(
    vec_raw: dict[str, float],
    bm25_raw: dict[str, float],
    candidates: set[str],
    k_const: int = 60,
) -> dict[str, float]:
    """Reciprocal Rank Fusion over the two raw score lists."""
    def ranks(raw: dict[str, float]) -> dict[str, int]:
        ordered = sorted(raw, key=lambda c: raw[c], reverse=True)
        return {cid: i + 1 for i, cid in enumerate(ordered)}

    vr, br = ranks(vec_raw), ranks(bm25_raw)
    fused: dict[str, float] = {}
    for cid in candidates:
        score = 0.0
        if cid in vr:
            score += 1.0 / (k_const + vr[cid])
        if cid in br:
            score += 1.0 / (k_const + br[cid])
        fused[cid] = score
    return fused


def trace_table(hits: list[RetrievalHit]) -> list[dict]:
    """Convert hits into plain dict rows for display (Streamlit / notebook)."""
    return [
        {
            "rank": h.rank,
            "chunk_id": h.chunk_id,
            "source": h.source,
            "fused": h.score,
            "vector": h.vector_score,
            "bm25": h.bm25_score,
            "cosine": h.raw_vector_score,
            "snippet": h.snippet(),
        }
        for h in hits
    ]


if __name__ == "__main__":
    from .config import DEFAULT_CONFIG

    demo = retrieve("What is the return window for most products?", DEFAULT_CONFIG)
    for h in demo:
        print(f"#{h.rank} {h.source}  fused={h.score} (vec={h.vector_score}, bm25={h.bm25_score})")
        print(f"     {h.snippet()}")
