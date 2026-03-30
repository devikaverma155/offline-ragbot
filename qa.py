"""
qa.py — Retrieval-Augmented Q&A over ingested documents.

Flow:
  user question → embed → ChromaDB top-k → build context → LLM → answer + sources
"""

from __future__ import annotations

import logging

from llm import ask_llm
from retriever import build_context, retrieve

logger = logging.getLogger(__name__)

# ── Prompts ────────────────────────────────────────────────────────────────────

QA_PROMPT = """\
You are a knowledgeable study assistant. Answer the question using ONLY the context provided.
If the answer is not in the context, say exactly: "I don't have enough information in the documents to answer this."
Keep your answer clear, accurate, and concise (2-5 sentences unless more detail is needed).

Context:
{context}

Question: {question}

Answer:"""

SUMMARY_PROMPT = """\
You are a study assistant. Read the following document excerpts and write a clear, structured summary.
Highlight the key points, main ideas, and important facts.

Document excerpts:
{context}

Summary:"""

EXPLAIN_PROMPT = """\
You are a teacher explaining a concept to a student.
Using ONLY the context below, explain "{topic}" in simple, clear language.
Use examples if they appear in the context.

Context:
{context}

Explanation of "{topic}":"""


# ── Core functions ─────────────────────────────────────────────────────────────

def answer_question(
    question: str,
    top_k: int = 5,
    source_filter: str | None = None,
) -> dict:
    """
    Answer a question via RAG.

    Returns:
        {
            "answer":  str,
            "sources": list[str],   # "filename (p.N)"
            "chunks":  list[dict],  # raw retrieved chunks for inspection
        }
    """
    chunks = retrieve(question, top_k=top_k, source_filter=source_filter)

    if not chunks:
        return {
            "answer":  "No documents found in the knowledge base. Please add documents first.",
            "sources": [],
            "chunks":  [],
        }

    context = build_context(chunks)
    prompt  = QA_PROMPT.format(context=context, question=question)
    answer  = ask_llm(prompt)

    sources = sorted({f"{c['source']} (p.{c['page']})" for c in chunks})
    return {"answer": answer, "sources": sources, "chunks": chunks}


def summarize_topic(
    topic: str,
    top_k: int = 8,
    source_filter: str | None = None,
) -> dict:
    """
    Generate a summary of a topic from the knowledge base.

    Returns: {summary, sources}
    """
    chunks  = retrieve(topic, top_k=top_k, source_filter=source_filter)
    if not chunks:
        return {"summary": "No relevant content found.", "sources": []}

    context = build_context(chunks, max_chars=4000)
    prompt  = SUMMARY_PROMPT.format(context=context)
    summary = ask_llm(prompt)

    sources = sorted({f"{c['source']} (p.{c['page']})" for c in chunks})
    return {"summary": summary, "sources": sources}


def explain_concept(
    topic: str,
    top_k: int = 5,
    source_filter: str | None = None,
) -> dict:
    """
    Explain a concept in simple language using document context.

    Returns: {explanation, sources}
    """
    chunks = retrieve(topic, top_k=top_k, source_filter=source_filter)
    if not chunks:
        return {"explanation": "No relevant content found.", "sources": []}

    context     = build_context(chunks)
    prompt      = EXPLAIN_PROMPT.format(topic=topic, context=context)
    explanation = ask_llm(prompt)

    sources = sorted({f"{c['source']} (p.{c['page']})" for c in chunks})
    return {"explanation": explanation, "sources": sources}
