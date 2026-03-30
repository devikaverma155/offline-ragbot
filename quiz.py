"""
quiz.py — Quiz generation and key-question extraction from documents.

Features:
  • MCQ (multiple choice) generation
  • Short-answer question generation
  • Key exam question extraction
  • Export to .txt file
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from pathlib import Path

from llm import ask_llm
from retriever import build_context, retrieve, retrieve_multi_query

logger = logging.getLogger(__name__)

EXPORTS_DIR = Path(__file__).parent / "data" / "exports"


# ── Prompts ────────────────────────────────────────────────────────────────────

MCQ_PROMPT = """\
You are an expert teacher creating a quiz. Based on the text below, generate {n} multiple-choice questions.

Rules:
- Each question must have exactly 4 options labelled A, B, C, D
- Exactly one option is correct
- Difficulty level: {difficulty}
- Base every question strictly on the provided text
- Include a one-sentence explanation for the correct answer

Text:
{context}

Return ONLY a valid JSON array — no markdown fences, no extra text:
[
  {{
    "question": "...",
    "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
    "answer": "A",
    "explanation": "..."
  }}
]"""

SHORT_ANSWER_PROMPT = """\
You are an expert teacher creating a quiz. Based on the text below, generate {n} short-answer questions.

Rules:
- Each answer should be 1-3 sentences
- Difficulty level: {difficulty}
- Base every question strictly on the provided text

Text:
{context}

Return ONLY a valid JSON array — no markdown fences, no extra text:
[
  {{
    "question": "...",
    "answer": "..."
  }}
]"""

KEY_QUESTIONS_PROMPT = """\
You are an expert teacher. Read the following text and identify the {n} most important questions a student must be able to answer after studying it.

Focus on: core concepts, definitions, cause-effect relationships, processes, and key facts.

Text:
{context}

Return ONLY a valid JSON array of question strings — no markdown fences, no extra text:
["Question 1?", "Question 2?", ...]"""

TRUE_FALSE_PROMPT = """\
You are an expert teacher. Based on the text below, generate {n} true/false statements.
Mix roughly half true and half false. For false statements, make them plausible but clearly wrong based on the text.

Text:
{context}

Return ONLY a valid JSON array — no markdown fences, no extra text:
[
  {{
    "statement": "...",
    "answer": "True",
    "explanation": "..."
  }}
]"""


# ── JSON extraction helper ─────────────────────────────────────────────────────

def _extract_json(text: str) -> list:
    """Extract a JSON array from LLM output that may have surrounding text."""
    # Strip markdown fences
    text = re.sub(r"```(?:json)?", "", text).strip()

    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Find the first [...] block
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    logger.warning("Could not parse JSON from LLM output:\n%s", text[:300])
    return []


# ── Quiz generation ────────────────────────────────────────────────────────────

def generate_mcq(
    topic: str,
    num_questions: int = 5,
    difficulty: str = "medium",
    source_filter: str | None = None,
) -> list[dict]:
    """
    Generate multiple-choice questions on *topic* from the knowledge base.

    Returns list of {question, options, answer, explanation}.
    """
    chunks  = retrieve(topic, top_k=7, source_filter=source_filter)
    context = build_context(chunks, max_chars=3500)
    prompt  = MCQ_PROMPT.format(n=num_questions, difficulty=difficulty, context=context)
    return _extract_json(ask_llm(prompt))


def generate_short_answer(
    topic: str,
    num_questions: int = 5,
    difficulty: str = "medium",
    source_filter: str | None = None,
) -> list[dict]:
    """
    Generate short-answer questions on *topic*.

    Returns list of {question, answer}.
    """
    chunks  = retrieve(topic, top_k=7, source_filter=source_filter)
    context = build_context(chunks, max_chars=3500)
    prompt  = SHORT_ANSWER_PROMPT.format(n=num_questions, difficulty=difficulty, context=context)
    return _extract_json(ask_llm(prompt))


def generate_true_false(
    topic: str,
    num_questions: int = 5,
    source_filter: str | None = None,
) -> list[dict]:
    """
    Generate true/false statements on *topic*.

    Returns list of {statement, answer, explanation}.
    """
    chunks  = retrieve(topic, top_k=6, source_filter=source_filter)
    context = build_context(chunks, max_chars=3000)
    prompt  = TRUE_FALSE_PROMPT.format(n=num_questions, context=context)
    return _extract_json(ask_llm(prompt))


def extract_key_questions(
    topic: str,
    num_questions: int = 10,
    source_filter: str | None = None,
) -> list[str]:
    """
    Extract the most important exam questions from documents on *topic*.

    Returns a list of question strings.
    """
    # Use multiple sub-queries for better coverage
    sub_queries = [topic, f"important concepts {topic}", f"definitions {topic}"]
    chunks  = retrieve_multi_query(sub_queries, top_k=5, source_filter=source_filter)
    context = build_context(chunks, max_chars=4000)
    prompt  = KEY_QUESTIONS_PROMPT.format(n=num_questions, context=context)
    result  = _extract_json(ask_llm(prompt))

    # Result should be list of strings; handle if LLM returns list of dicts
    if result and isinstance(result[0], dict):
        return [item.get("question", str(item)) for item in result]
    return [str(q) for q in result]


# ── Export ─────────────────────────────────────────────────────────────────────

def export_quiz(
    questions: list,
    quiz_type: str = "mcq",
    topic: str = "",
    include_answers: bool = True,
) -> str:
    """
    Export quiz to a .txt file in data/exports/.

    Returns the absolute path of the saved file.
    """
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"quiz_{quiz_type}_{ts}.txt"
    filepath = EXPORTS_DIR / filename

    with open(filepath, "w", encoding="utf-8") as f:
        title = quiz_type.upper().replace("_", " ")
        f.write(f"{'='*60}\n")
        f.write(f"  {title} QUIZ\n")
        if topic:
            f.write(f"  Topic: {topic}\n")
        f.write(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write(f"{'='*60}\n\n")

        if quiz_type == "mcq":
            for i, q in enumerate(questions, 1):
                f.write(f"Q{i}. {q.get('question', '')}\n\n")
                for opt, text in q.get("options", {}).items():
                    f.write(f"     {opt}.  {text}\n")
                if include_answers:
                    f.write(f"\n  ✓  Correct answer: {q.get('answer', '?')}\n")
                    if q.get("explanation"):
                        f.write(f"     Explanation: {q['explanation']}\n")
                f.write("\n" + "-"*50 + "\n\n")

        elif quiz_type == "short_answer":
            for i, q in enumerate(questions, 1):
                f.write(f"Q{i}. {q.get('question', '')}\n\n")
                if include_answers:
                    f.write(f"  Answer: {q.get('answer', '')}\n")
                f.write("\n" + "-"*50 + "\n\n")

        elif quiz_type == "true_false":
            for i, q in enumerate(questions, 1):
                f.write(f"Q{i}. {q.get('statement', '')}\n\n")
                f.write("     [ ] True     [ ] False\n")
                if include_answers:
                    f.write(f"\n  ✓  Answer: {q.get('answer', '?')}\n")
                    if q.get("explanation"):
                        f.write(f"     Explanation: {q['explanation']}\n")
                f.write("\n" + "-"*50 + "\n\n")

        elif quiz_type == "key_questions":
            for i, q in enumerate(questions, 1):
                f.write(f"{i:>2}. {q}\n\n")

    return str(filepath)
