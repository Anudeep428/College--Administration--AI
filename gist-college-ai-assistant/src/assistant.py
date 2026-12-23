"""
Main orchestrator for the GIST College Administration AI Assistant.

Wires together the knowledge base, TF-IDF retrievers, and the answerer, and
exposes a simple `CollegeAssistant.ask()` API plus a CLI.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import COLLEGE_NAME, COLLEGE_WEBSITE, STREAMLIT_PORT
from src.knowledge_base import get_knowledge_base
from src.retriever import ChunkRetriever, FaqMatcher
from src.answerer import Answerer


class CollegeAssistant:
    """End-to-end RAG assistant for GIST college administration."""

    def __init__(self) -> None:
        kb = get_knowledge_base()
        self.chunks = kb["chunks"]
        self.faqs = kb["faqs"]

        self.retriever = ChunkRetriever(self.chunks)
        self.faq_matcher = FaqMatcher(self.faqs)
        self.answerer = Answerer(self.retriever, self.faq_matcher, self.faqs)

    def ask(self, question: str, top_k: int | None = None) -> dict:
        """Ask the assistant a question and return an answer dict."""
        return self.answerer.answer(question, top_k=top_k)

    def suggested_questions(self) -> list[str]:
        """Return a curated list of new-student questions for the UI."""
        return [
            "What is GIST college?",
            "What B.Tech courses are offered at GIST?",
            "What is the 2025–26 B.Tech CSE fee?",
            "What are the admission requirements for B.Tech?",
            "Who is the principal of GIST?",
            "What is the placement package and top recruiters?",
            "What are the college timings?",
            "Does GIST have hostels and transport?",
        ]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _print_result(result: dict) -> None:
    print(f"\n🎓 {COLLEGE_NAME} Assistant:\n")
    print(result["answer"])
    print(f"\n⏱  {result['latency_ms']} ms  |  mode: {result['mode']}")
    if result.get("sources"):
        print("\n📚 Sources:")
        for s in result["sources"]:
            print(f"   • {s['title']} — {s['url']}  (relevance: {s['similarity']})")
    print("-" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"{COLLEGE_NAME} — AI Administration Assistant (RAG)"
    )
    sub = parser.add_subparsers(dest="command")

    p_ask = sub.add_parser("ask", help="Ask one question and exit")
    p_ask.add_argument("question", nargs="+", help="Question text")

    sub.add_parser("chat", help="Interactive terminal chat")
    sub.add_parser("kb", help="Show the knowledge base summary")

    p_ui = sub.add_parser("ui", help="Launch the Streamlit web UI")
    p_ui.add_argument("--port", type=int, default=STREAMLIT_PORT)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    if args.command == "ui":
        import subprocess
        app_path = PROJECT_ROOT / "app" / "streamlit_app.py"
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", str(app_path),
             "--server.port", str(args.port)]
        )
        return

    assistant = CollegeAssistant()

    if args.command == "kb":
        print(f"📚 Handbook chunks: {len(assistant.chunks)}")
        print(f"❓ FAQ items: {len(assistant.faqs)}")
        for c in assistant.chunks:
            print(f"   {c.chunk_id} | {c.char_count:4d} chars | {c.section}")
        return

    if args.command == "ask":
        question = " ".join(args.question)
        _print_result(assistant.ask(question))
        return

    if args.command == "chat":
        print(f"\n🎓 {COLLEGE_NAME} — AI Administration Assistant")
        print("Type your question, or 'exit' to quit.\n")
        while True:
            try:
                q = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break
            if q.lower() in {"exit", "quit"}:
                print("Goodbye!")
                break
            if not q:
                continue
            _print_result(assistant.ask(q))


if __name__ == "__main__":
    main()
