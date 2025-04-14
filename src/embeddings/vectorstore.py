"""
ChromaDB vector store using local sentence-transformers embeddings.
No external embedding API key required.
"""

import os
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

CHROMA_DIR = Path(__file__).resolve().parents[2] / "chroma_db"
COLLECTION_NAME = "football_analytics"
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")


def _get_client() -> chromadb.PersistentClient:
    CHROMA_DIR.mkdir(exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def _get_embedding_fn() -> embedding_functions.SentenceTransformerEmbeddingFunction:
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )


def get_or_create_collection() -> chromadb.Collection:
    client = _get_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=_get_embedding_fn(),
        metadata={"hnsw:space": "cosine"},
    )


def ingest_chunks(chunks: list[dict]) -> int:
    """Upsert all chunks into ChromaDB. Returns the count ingested."""
    collection = get_or_create_collection()

    ids, documents, metadatas = [], [], []
    for i, chunk in enumerate(chunks):
        chunk_id = _build_id(chunk, i)
        ids.append(chunk_id)
        documents.append(chunk["text"])
        # ChromaDB metadata values must be str | int | float | bool
        metadatas.append({k: _safe_meta(v) for k, v in chunk["metadata"].items()})

    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return len(ids)


def similarity_search(
    query: str,
    n_results: int = 6,
    where: dict | None = None,
) -> list[dict]:
    """Return top-n chunks most relevant to the query."""
    collection = get_or_create_collection()
    kwargs: dict = {"query_texts": [query], "n_results": min(n_results, collection.count() or 1)}
    if where:
        kwargs["where"] = where

    results = collection.query(**kwargs)
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    distances = results["distances"][0]

    return [
        {"text": doc, "metadata": meta, "distance": dist}
        for doc, meta, dist in zip(docs, metas, distances)
    ]


def collection_stats() -> dict:
    collection = get_or_create_collection()
    return {
        "total_chunks": collection.count(),
        "collection_name": COLLECTION_NAME,
        "embed_model": EMBED_MODEL,
        "persist_dir": str(CHROMA_DIR),
    }


def reset_collection() -> None:
    client = _get_client()
    client.delete_collection(COLLECTION_NAME)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_id(chunk: dict, idx: int) -> str:
    meta = chunk["metadata"]
    parts = [meta.get("chunk_type", "chunk"), str(idx)]
    if "match_id" in meta:
        parts.append(meta["match_id"])
    if "player_id" in meta:
        parts.append(meta["player_id"])
    return "_".join(parts)


def _safe_meta(val):
    if isinstance(val, list):
        return ", ".join(str(v) for v in val)
    if isinstance(val, (str, int, float, bool)):
        return val
    return str(val)
