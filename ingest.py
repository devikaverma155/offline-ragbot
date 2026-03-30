"""
ingest.py — Load documents into ChromaDB vector store.

Supports: PDF, TXT, MD
Chunks text, embeds with sentence-transformers (offline), stores in ChromaDB.

Usage:
    from ingest import ingest_file, ingest_knowledge_folder, list_ingested_docs
"""

import hashlib
import logging
import os
from pathlib import Path

import chromadb
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR       = Path(__file__).parent
CHROMA_PATH    = BASE_DIR / "data" / "chroma"
KNOWLEDGE_PATH = BASE_DIR / "knowledge"

# ── Config ─────────────────────────────────────────────────────────────────────
EMBED_MODEL  = "all-MiniLM-L6-v2"   # 90 MB, fully offline after first download
CHUNK_SIZE   = 800
CHUNK_OVERLAP = 100


# ── ChromaDB helpers ───────────────────────────────────────────────────────────

def get_chroma_client() -> chromadb.PersistentClient:
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_PATH))


def get_collection(client: chromadb.PersistentClient):
    return client.get_or_create_collection(
        name="ragbot",
        metadata={"hnsw:space": "cosine"},
    )


# ── Text extraction ────────────────────────────────────────────────────────────

def extract_text_pdf(pdf_path: str) -> list[dict]:
    """Return list of {page, text} dicts from a PDF."""
    doc = fitz.open(pdf_path)
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text().strip()
        if text:
            pages.append({"page": i + 1, "text": text})
    doc.close()
    return pages


def extract_text_txt(txt_path: str) -> list[dict]:
    """Return list of {page, text} dicts from a plain-text file."""
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read().strip()
    return [{"page": 1, "text": text}] if text else []


# ── Chunking ───────────────────────────────────────────────────────────────────

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks."""
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start : start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks


# ── Ingest ─────────────────────────────────────────────────────────────────────

def ingest_file(file_path: str) -> int:
    """
    Ingest a single file into ChromaDB.
    Returns the number of chunks added/updated.

    Voice/CLI: "Add this file to knowledge base"
    """
    path = Path(file_path)
    ext  = path.suffix.lower()

    if ext == ".pdf":
        pages = extract_text_pdf(file_path)
    elif ext in (".txt", ".md"):
        pages = extract_text_txt(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}  (supported: .pdf .txt .md)")

    if not pages:
        logger.warning("No text extracted from %s", path.name)
        return 0

    model      = SentenceTransformer(EMBED_MODEL)
    client     = get_chroma_client()
    collection = get_collection(client)

    total = 0
    for page_data in pages:
        chunks = chunk_text(page_data["text"])
        for idx, chunk in enumerate(chunks):
            uid = hashlib.md5(
                f"{path.name}|p{page_data['page']}|c{idx}|{chunk[:40]}".encode()
            ).hexdigest()

            collection.upsert(
                ids=[uid],
                embeddings=[model.encode(chunk).tolist()],
                documents=[chunk],
                metadatas=[{
                    "source": path.name,
                    "page":   page_data["page"],
                    "chunk":  idx,
                }],
            )
            total += 1

    logger.info("Ingested %d chunks from %s", total, path.name)
    return total


def ingest_knowledge_folder() -> dict[str, int | str]:
    """
    Ingest every supported file in the knowledge/ folder.
    Returns {filename: chunk_count_or_error_string}.
    """
    KNOWLEDGE_PATH.mkdir(exist_ok=True)
    results = {}
    supported = {".pdf", ".txt", ".md"}

    for f in sorted(KNOWLEDGE_PATH.iterdir()):
        if f.suffix.lower() in supported:
            try:
                results[f.name] = ingest_file(str(f))
            except Exception as exc:
                results[f.name] = f"Error: {exc}"

    return results


# ── Inspection ─────────────────────────────────────────────────────────────────

def list_ingested_docs() -> list[str]:
    """Return sorted list of document names currently in the vector store."""
    client     = get_chroma_client()
    collection = get_collection(client)
    results    = collection.get(include=["metadatas"])
    sources    = {m["source"] for m in results["metadatas"]}
    return sorted(sources)


def delete_doc(source_name: str) -> int:
    """
    Delete all chunks belonging to a document.
    Returns the number of chunks removed.
    """
    client     = get_chroma_client()
    collection = get_collection(client)
    results    = collection.get(
        where={"source": source_name}, include=["metadatas"]
    )
    ids = results["ids"]
    if ids:
        collection.delete(ids=ids)
    return len(ids)


def get_doc_stats() -> dict:
    """Return {doc_name: chunk_count} for every ingested document."""
    client     = get_chroma_client()
    collection = get_collection(client)
    results    = collection.get(include=["metadatas"])
    stats: dict[str, int] = {}
    for m in results["metadatas"]:
        stats[m["source"]] = stats.get(m["source"], 0) + 1
    return stats
