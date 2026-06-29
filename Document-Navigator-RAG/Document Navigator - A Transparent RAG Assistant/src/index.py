"""Vector indexing over chunked PDF text using Chroma + local embeddings.

A persistent Chroma collection stores chunk embeddings (computed with a local
sentence-transformers model) together with provenance metadata. The collection
name encodes the chunk parameters so several chunking configurations can coexist
side by side during the tuning sweep.
"""
from __future__ import annotations

import functools

import chromadb
from chromadb.utils import embedding_functions

from . import config
from .chunk import Chunk, chunk_pages
from .config import RAGConfig
from .ingest import ingest


@functools.lru_cache(maxsize=1)
def _client() -> "chromadb.api.ClientAPI":
    """Return a cached persistent Chroma client."""
    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


@functools.lru_cache(maxsize=1)
def _embedding_fn() -> embedding_functions.SentenceTransformerEmbeddingFunction:
    """Return a cached local sentence-transformers embedding function."""
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=config.EMBEDDING_MODEL
    )


def build_index(cfg: RAGConfig, rebuild: bool = False) -> "chromadb.api.models.Collection.Collection":
    """Build (or load) a Chroma collection for the given configuration.

    Args:
        cfg: Pipeline configuration (drives chunking + collection name).
        rebuild: When True, delete and recreate the collection from scratch.

    Returns:
        The populated Chroma collection.
    """
    client = _client()
    name = cfg.collection_name()

    existing = {c.name for c in client.list_collections()}
    if name in existing and not rebuild:
        return client.get_collection(name=name, embedding_function=_embedding_fn())

    if name in existing:
        client.delete_collection(name=name)

    collection = client.create_collection(
        name=name,
        embedding_function=_embedding_fn(),
        metadata={
            "chunk_size": cfg.chunk_size,
            "overlap": cfg.overlap,
            "hnsw:space": "cosine",
        },
    )

    chunks = chunk_pages(ingest(), cfg)
    collection.add(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        metadatas=[
            {"file": c.file, "page": c.page, "index": c.index} for c in chunks
        ],
    )
    return collection


def load_index(cfg: RAGConfig) -> "chromadb.api.models.Collection.Collection":
    """Load an existing collection, building it on first use."""
    return build_index(cfg, rebuild=False)


def get_chunks(cfg: RAGConfig) -> list[Chunk]:
    """Return the chunk objects for the given config (used by BM25 retrieval)."""
    return chunk_pages(ingest(), cfg)


if __name__ == "__main__":
    collection = build_index(config.DEFAULT_CONFIG, rebuild=True)
    print(
        f"Built collection '{collection.name}' with {collection.count()} chunks "
        f"(chunk_size={config.DEFAULT_CONFIG.chunk_size}, "
        f"overlap={config.DEFAULT_CONFIG.overlap})."
    )
