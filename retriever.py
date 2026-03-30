"""
retriever.py — Semantic search over the ChromaDB vector store.

Uses the same embedding model as ingest.py so vectors are comparable.
"""

from __future__ import annotations

import logging
from pathlib import Path

from sentence_transformers import SentenceTransformer

from ingest import EMBED_MODEL, get_chroma_client, get_collection

logger = logging.getLogger(__name__)


def retrieve(
    query: str,
    top_k: int = 5,
    source_filter: str | None = None,
) -> list[dict]:
    """
    Retrieve the top-k most relevant chunks for *query*.

    Args:
        query:         The user's question or topic.
        top_k:         Number of chunks to return.
        source_filter: If given, restrict search to a single document name.

    Returns:
        List of dicts with keys: text, source, page, score (0-1, higher = better).
    """
    model      = SentenceTransformer(EMBED_MODEL)
    embedding  = model.encode(query).tolist()

    client     = get_chroma_client()
    collection = get_collection(client)

    # Guard: if collection is empty return early
    total = collection.count()
    if total == 0:
        logger.warning("Vector store is empty — no documents ingested yet.")
        return []

    # Clamp top_k to what's actually stored
    safe_k = min(top_k, total)

    query_kwargs: dict = dict(
        query_embeddings=[embedding],
        n_results=safe_k,
        include=["documents", "metadatas", "distances"],
    )
    if source_filter:
        query_kwargs["where"] = {"source": source_filter}

    results = collection.query(**query_kwargs)

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append(
            {
                "text":   doc,
                "source": meta["source"],
                "page":   meta["page"],
                "score":  round(1.0 - float(dist), 4),   # cosine similarity
            }
        )

    # Sort by relevance (highest score first)
    chunks.sort(key=lambda x: x["score"], reverse=True)
    return chunks


def retrieve_multi_query(
    queries: list[str],
    top_k: int = 5,
    source_filter: str | None = None,
) -> list[dict]:
    """
    Run multiple queries and merge results (de-duplicated by text content).
    Useful for quiz generation where we want broad coverage.
    """
    seen:    set[str]  = set()
    merged:  list[dict] = []

    for q in queries:
        for chunk in retrieve(q, top_k=top_k, source_filter=source_filter):
            key = chunk["text"][:80]
            if key not in seen:
                seen.add(key)
                merged.append(chunk)

    merged.sort(key=lambda x: x["score"], reverse=True)
    return merged[:top_k * len(queries)]


def build_context(chunks: list[dict], max_chars: int = 3500) -> str:
    """
    Concatenate chunk texts into a single context string for the LLM prompt.
    Stops when max_chars is reached to keep prompts manageable.
    """
    parts:  list[str] = []
    total = 0

    for c in chunks:
        block = f"[{c['source']} | p.{c['page']}]\n{c['text']}"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)

    return "\n\n---\n\n".join(parts)
