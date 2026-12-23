"""
GIST College Administration AI Assistant — single entry point.

Usage:
    python run.py ui                       # Launch the Streamlit web UI
    python run.py chat                     # Interactive terminal chat
    python run.py ask "your question"      # Ask one question
    python run.py kb                       # Show knowledge base summary
"""

from src.assistant import main

if __name__ == "__main__":
    main()
