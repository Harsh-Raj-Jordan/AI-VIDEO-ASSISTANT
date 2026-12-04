import os
from typing import Callable

from dotenv import load_dotenv

load_dotenv()  # Must run before importing core modules that read env vars

from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions,
)
from core.rag_engine import ask_question, build_rag_chain
from core.summarizer import generate_title, summarize
from core.transcriber import transcribe_all
from utils.audio_processor import process_input

SUPPORTED_LANGUAGES = {"english", "hinglish"}


def _notify(on_step: Callable[[str, str], None] | None, step: str, state: str) -> None:
    if on_step is not None:
        on_step(step, state)


def run_pipeline(
    source: str,
    language: str = "english",
    on_step: Callable[[str, str], None] | None = None,
) -> dict:
    """Run the full video/audio analysis pipeline and return results + RAG chain."""
    source = (source or "").strip()
    if not source:
        raise ValueError("Source YouTube URL or local file path cannot be empty.")

    if not source.startswith(("http://", "https://")) and not os.path.exists(source):
        raise FileNotFoundError(f"Local file not found: {source}")

    language = (language or "english").strip().lower()
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported language '{language}'. Choose from: {', '.join(sorted(SUPPORTED_LANGUAGES))}."
        )

    _notify(on_step, "audio", "active")
    chunks = process_input(source)
    if not chunks:
        raise ValueError("Audio processing produced no chunks.")
    _notify(on_step, "audio", "done")

    _notify(on_step, "transcript", "active")
    transcript = transcribe_all(chunks, language)
    if not transcript or not transcript.strip():
        raise ValueError("Transcription produced no text. Please check the audio or language selection.")
    _notify(on_step, "transcript", "done")

    _notify(on_step, "title", "active")
    title = generate_title(transcript)
    _notify(on_step, "title", "done")

    _notify(on_step, "summary", "active")
    summary = summarize(transcript)
    _notify(on_step, "summary", "done")

    _notify(on_step, "extract", "active")
    action_items = extract_action_items(transcript)
    decisions = extract_key_decisions(transcript)
    questions = extract_questions(transcript)
    _notify(on_step, "extract", "done")

    _notify(on_step, "rag", "active")
    rag_chain = build_rag_chain(transcript)
    _notify(on_step, "rag", "done")

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
    }


def format_report_markdown(result: dict) -> str:
    """Format analysis results as a downloadable Markdown report."""
    return (
        f"# {result.get('title', 'Untitled Video')}\n\n"
        f"## Summary\n\n{result.get('summary', '')}\n\n"
        f"## Action Items\n\n{result.get('action_items', '')}\n\n"
        f"## Key Decisions\n\n{result.get('key_decisions', '')}\n\n"
        f"## Open Questions\n\n{result.get('open_questions', '')}\n\n"
        f"## Full Transcript\n\n{result.get('transcript', '')}\n"
    )


if __name__ == "__main__":
    print("Starting AI Video Assistant")
    try:
        source = input("Enter YouTube URL or local file path: ").strip()
        language = input("Language (english/hinglish) [english]: ").strip() or "english"
        result = run_pipeline(source, language)
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.")
        raise SystemExit(0)
    except Exception as exc:
        print(f"\nError: {exc}")
        raise SystemExit(1)

    print("\n" + "=" * 60)
    print(f"Title: {result['title']}")
    print(f"\nSummary:\n{result['summary']}")
    print(f"\nAction Items:\n{result['action_items']}")
    print(f"\nKey Decisions:\n{result['key_decisions']}")
    print(f"\nOpen Questions:\n{result['open_questions']}")
    print("=" * 60)

    print("\nChat with your meeting (type 'exit' to quit)\n")
    rag_chain = result["rag_chain"]
    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        if not question:
            continue
        answer = ask_question(rag_chain, question)
        print(f"\nAssistant: {answer}\n")
