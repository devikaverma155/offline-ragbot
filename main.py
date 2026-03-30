"""
main.py — RAGBot: Offline AI Study & Research Assistant

Run:   python main.py
Needs: ollama serve  (in a separate terminal)
       ollama pull mistral  (first time only)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table
from rich import box

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s | %(name)s | %(message)s",
)

console = Console()

BANNER = """\
[bold cyan]
 ██████╗  █████╗  ██████╗ ██████╗  ██████╗ ████████╗
 ██╔══██╗██╔══██╗██╔════╝ ██╔══██╗██╔═══██╗╚══██╔══╝
 ██████╔╝███████║██║  ███╗██████╔╝██║   ██║   ██║
 ██╔══██╗██╔══██║██║   ██║██╔══██╗██║   ██║   ██║
 ██║  ██║██║  ██║╚██████╔╝██████╔╝╚██████╔╝   ██║
 ╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝ ╚═════╝  ╚═════╝   ╚═╝
[/bold cyan][dim]  Offline AI Study & Research Assistant[/dim]
[dim]  Powered by ChromaDB · sentence-transformers · Ollama[/dim]
"""


# ── Helpers ────────────────────────────────────────────────────────────────────

def _spin(description: str):
    """Context manager: show a spinner while work is in progress."""
    return Progress(
        SpinnerColumn(),
        TextColumn(f"[bold cyan]{description}[/bold cyan]"),
        transient=True,
        console=console,
    )


def _pick_doc(label: str = "Filter to a specific document?") -> str | None:
    """Prompt the user to optionally pick one document from the index."""
    from ingest import list_ingested_docs

    docs = list_ingested_docs()
    if not docs:
        return None
    if len(docs) == 1:
        return docs[0]

    if not Confirm.ask(label, default=False):
        return None

    tbl = Table(show_header=False, box=box.SIMPLE, padding=(0, 1))
    for i, d in enumerate(docs, 1):
        tbl.add_row(f"[cyan]{i}[/cyan]", d)
    console.print(tbl)

    idx = IntPrompt.ask("Document number", default=1)
    if 1 <= idx <= len(docs):
        return docs[idx - 1]
    return None


# ── Status panel ───────────────────────────────────────────────────────────────

def show_status() -> None:
    from ingest import get_doc_stats
    from llm import get_status

    st   = get_status()
    docs = get_doc_stats()

    tbl = Table(show_header=False, box=box.SIMPLE, padding=(0, 1))

    # LLM
    if st["ollama_running"]:
        model_names = ", ".join(st["models"][:4]) or "none pulled"
        tbl.add_row(
            "Ollama LLM:",
            "[green]✓ Running[/green]",
            f"[dim]active: {st['active_model']}  |  available: {model_names}[/dim]",
        )
    else:
        tbl.add_row(
            "Ollama LLM:",
            "[red]✗ Offline[/red]",
            "[dim]run: ollama serve   then: ollama pull mistral[/dim]",
        )

    # Vector DB
    total_chunks = sum(docs.values())
    doc_list     = ", ".join(list(docs.keys())[:3])
    if len(docs) > 3:
        doc_list += f" +{len(docs)-3} more"
    tbl.add_row(
        "Knowledge Base:",
        f"[green]{len(docs)} doc(s)[/green]" if docs else "[yellow]empty[/yellow]",
        f"[dim]{total_chunks} chunks  {('| ' + doc_list) if doc_list else ''}[/dim]",
    )

    console.print(Panel(tbl, title="[bold]System Status[/bold]", border_style="cyan"))

    if not st["ollama_running"]:
        console.print(
            "\n[yellow]⚠  Ollama is not running. "
            "Open a new terminal and run:[/yellow]\n"
            "   [bold]ollama serve[/bold]\n"
            "   [bold]ollama pull mistral[/bold]   ← first time only\n"
        )


# ── Menu handlers ──────────────────────────────────────────────────────────────

def menu_add_docs() -> None:
    console.print("\n[bold cyan]── Add / Index Documents ──[/bold cyan]")
    knowledge_dir = Path(__file__).parent / "knowledge"
    knowledge_dir.mkdir(exist_ok=True)
    console.print(f"[dim]Drop your PDFs / TXTs / MDs into:[/dim] [bold]{knowledge_dir}[/bold]\n")

    console.print("  [1] Ingest all files in knowledge/ folder")
    console.print("  [2] Ingest a specific file (enter path)")
    console.print("  [3] List ingested documents + chunk counts")
    console.print("  [4] Delete a document from the index")
    choice = Prompt.ask("\nChoice", choices=["1", "2", "3", "4"], default="1")

    if choice == "1":
        from ingest import ingest_knowledge_folder

        with _spin("Ingesting files…") as p:
            p.add_task("", total=None)
            results = ingest_knowledge_folder()

        if not results:
            console.print("[yellow]No supported files found in knowledge/ folder.[/yellow]")
            return

        tbl = Table("File", "Chunks Added", header_style="bold cyan", box=box.SIMPLE)
        for name, val in results.items():
            colour = "red" if str(val).startswith("Error") else "green"
            tbl.add_row(name, f"[{colour}]{val}[/{colour}]")
        console.print(tbl)

    elif choice == "2":
        path = Prompt.ask("File path").strip().strip("'\"")
        if not Path(path).exists():
            console.print(f"[red]File not found: {path}[/red]")
            return
        from ingest import ingest_file

        with _spin(f"Ingesting {Path(path).name}…") as p:
            p.add_task("", total=None)
            count = ingest_file(path)
        console.print(f"[green]✓ Added {count} chunks from {Path(path).name}[/green]")

    elif choice == "3":
        from ingest import get_doc_stats

        stats = get_doc_stats()
        if not stats:
            console.print("[yellow]No documents indexed yet.[/yellow]")
            return
        tbl = Table("Document", "Chunks", header_style="bold cyan", box=box.SIMPLE)
        for name, cnt in stats.items():
            tbl.add_row(name, str(cnt))
        console.print(tbl)

    elif choice == "4":
        from ingest import delete_doc, list_ingested_docs

        docs = list_ingested_docs()
        if not docs:
            console.print("[yellow]No documents to delete.[/yellow]")
            return
        for i, d in enumerate(docs, 1):
            console.print(f"  [cyan]{i}[/cyan]  {d}")
        idx = IntPrompt.ask("Document number to delete", default=1)
        if 1 <= idx <= len(docs):
            removed = delete_doc(docs[idx - 1])
            console.print(f"[green]✓ Removed {removed} chunks for '{docs[idx-1]}'[/green]")


def menu_ask_question() -> None:
    console.print("\n[bold cyan]── Ask a Question (RAG Q&A) ──[/bold cyan]")
    from ingest import list_ingested_docs

    docs = list_ingested_docs()
    if not docs:
        console.print("[yellow]No documents indexed. Add documents first (option 1).[/yellow]")
        return

    console.print(f"[dim]Searching {len(docs)} document(s)[/dim]")
    source = _pick_doc()

    while True:
        question = Prompt.ask("\n[bold]Question[/bold]  [dim](type 'back' to return)[/dim]")
        if question.strip().lower() in ("back", "exit", "q", ""):
            break

        from qa import answer_question

        with _spin("Thinking…") as p:
            p.add_task("", total=None)
            result = answer_question(question, source_filter=source)

        console.print(
            Panel(
                Markdown(result["answer"]),
                title="[bold green]Answer[/bold green]",
                border_style="green",
            )
        )
        if result["sources"]:
            console.print(f"[dim]Sources: {', '.join(result['sources'])}[/dim]")


def menu_explain() -> None:
    console.print("\n[bold cyan]── Explain a Concept ──[/bold cyan]")
    from ingest import list_ingested_docs

    if not list_ingested_docs():
        console.print("[yellow]No documents indexed yet.[/yellow]")
        return

    topic  = Prompt.ask("Concept or topic to explain")
    source = _pick_doc()

    from qa import explain_concept

    with _spin(f"Explaining '{topic}'…") as p:
        p.add_task("", total=None)
        result = explain_concept(topic, source_filter=source)

    console.print(
        Panel(
            Markdown(result["explanation"]),
            title=f"[bold green]Explanation: {topic}[/bold green]",
            border_style="green",
        )
    )
    if result["sources"]:
        console.print(f"[dim]Sources: {', '.join(result['sources'])}[/dim]")


def menu_summarize() -> None:
    console.print("\n[bold cyan]── Summarize a Topic ──[/bold cyan]")
    from ingest import list_ingested_docs

    if not list_ingested_docs():
        console.print("[yellow]No documents indexed yet.[/yellow]")
        return

    topic  = Prompt.ask("Topic to summarize", default="main content")
    source = _pick_doc()

    from qa import summarize_topic

    with _spin("Summarizing…") as p:
        p.add_task("", total=None)
        result = summarize_topic(topic, source_filter=source)

    console.print(
        Panel(
            Markdown(result["summary"]),
            title="[bold green]Summary[/bold green]",
            border_style="green",
        )
    )
    if result["sources"]:
        console.print(f"[dim]Sources: {', '.join(result['sources'])}[/dim]")


def menu_quiz() -> None:
    console.print("\n[bold cyan]── Generate Quiz ──[/bold cyan]")
    from ingest import list_ingested_docs

    if not list_ingested_docs():
        console.print("[yellow]No documents indexed yet.[/yellow]")
        return

    topic = Prompt.ask("Topic / keywords to focus on", default="main concepts")

    console.print("\n  [1] Multiple Choice (MCQ)")
    console.print("  [2] Short Answer")
    console.print("  [3] True / False")
    qtype = Prompt.ask("Quiz type", choices=["1", "2", "3"], default="1")

    num  = IntPrompt.ask("Number of questions", default=5)
    diff = Prompt.ask("Difficulty", choices=["easy", "medium", "hard"], default="medium")

    source = _pick_doc()

    from quiz import (
        export_quiz,
        generate_mcq,
        generate_short_answer,
        generate_true_false,
    )

    type_map = {"1": "mcq", "2": "short_answer", "3": "true_false"}
    label_map = {"1": "MCQ", "2": "Short Answer", "3": "True / False"}

    with _spin(f"Generating {label_map[qtype]} questions…") as p:
        p.add_task("", total=None)
        if qtype == "1":
            questions = generate_mcq(topic, num, diff, source)
        elif qtype == "2":
            questions = generate_short_answer(topic, num, diff, source)
        else:
            questions = generate_true_false(topic, num, source)

    if not questions:
        console.print("[red]No questions generated. Try a broader topic or add more documents.[/red]")
        return

    console.print(f"\n[bold green]Generated {len(questions)} question(s):[/bold green]\n")

    if qtype == "1":  # MCQ
        for i, q in enumerate(questions, 1):
            console.print(f"[bold]Q{i}.[/bold]  {q.get('question', '')}\n")
            for opt, text in q.get("options", {}).items():
                console.print(f"      [cyan]{opt}[/cyan].  {text}")
            console.print(
                f"\n  [dim green]✓ {q.get('answer')}  —  {q.get('explanation', '')}[/dim green]\n"
            )
            console.rule(style="dim")

    elif qtype == "2":  # Short answer
        for i, q in enumerate(questions, 1):
            console.print(f"[bold]Q{i}.[/bold]  {q.get('question', '')}")
            console.print(f"  [dim green]Answer: {q.get('answer', '')}[/dim green]\n")
            console.rule(style="dim")

    else:  # True/False
        for i, q in enumerate(questions, 1):
            console.print(f"[bold]Q{i}.[/bold]  {q.get('statement', '')}")
            console.print(
                f"  [dim green]✓ {q.get('answer')}  —  {q.get('explanation', '')}[/dim green]\n"
            )
            console.rule(style="dim")

    if Confirm.ask("\nSave quiz to file?", default=True):
        show_answers = Confirm.ask("Include answers in the file?", default=True)
        path = export_quiz(questions, type_map[qtype], topic, include_answers=show_answers)
        console.print(f"[green]✓ Saved → {path}[/green]")


def menu_key_questions() -> None:
    console.print("\n[bold cyan]── Extract Key Exam Questions ──[/bold cyan]")
    from ingest import list_ingested_docs

    if not list_ingested_docs():
        console.print("[yellow]No documents indexed yet.[/yellow]")
        return

    topic  = Prompt.ask("Topic or chapter", default="all content")
    num    = IntPrompt.ask("How many key questions", default=10)
    source = _pick_doc()

    from quiz import export_quiz, extract_key_questions

    with _spin("Extracting key questions…") as p:
        p.add_task("", total=None)
        questions = extract_key_questions(topic, num, source)

    if not questions:
        console.print("[red]No questions extracted. Try a different topic.[/red]")
        return

    console.print(f"\n[bold green]{len(questions)} Key Questions:[/bold green]\n")
    for i, q in enumerate(questions, 1):
        console.print(f"  [cyan]{i:>2}.[/cyan]  {q}")

    if Confirm.ask("\nSave to file?", default=True):
        path = export_quiz(questions, "key_questions", topic)
        console.print(f"[green]✓ Saved → {path}[/green]")


# ── Main loop ──────────────────────────────────────────────────────────────────

MENU = [
    ("1", "Add / Index Documents",        menu_add_docs),
    ("2", "Ask a Question  (Q&A)",         menu_ask_question),
    ("3", "Explain a Concept",             menu_explain),
    ("4", "Summarize a Topic",             menu_summarize),
    ("5", "Generate Quiz",                 menu_quiz),
    ("6", "Extract Key Exam Questions",    menu_key_questions),
    ("7", "System Status",                 show_status),
    ("q", "Quit",                          None),
]


def main() -> None:
    console.print(BANNER)
    show_status()

    # Ensure folders exist
    (Path(__file__).parent / "knowledge").mkdir(exist_ok=True)
    (Path(__file__).parent / "data" / "exports").mkdir(parents=True, exist_ok=True)

    choices = [item[0] for item in MENU]

    while True:
        console.print("\n[bold]── Main Menu ──────────────────────────[/bold]")
        for key, label, _ in MENU:
            console.print(f"  [cyan]{key}[/cyan]  {label}")

        choice = Prompt.ask("\nChoose", choices=choices, default="1")

        if choice == "q":
            console.print("\n[dim]Goodbye! 👋[/dim]\n")
            break

        handler = next(fn for k, _, fn in MENU if k == choice)
        try:
            handler()
        except KeyboardInterrupt:
            console.print("\n[dim]Cancelled.[/dim]")
        except Exception as exc:
            console.print(f"\n[red bold]Error:[/red bold] {exc}")
            import traceback
            console.print(f"[dim]{traceback.format_exc()}[/dim]")


if __name__ == "__main__":
    main()
