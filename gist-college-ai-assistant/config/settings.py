"""
Configuration settings for the GIST College Administration AI Assistant.

All paths are relative to the project root. The defaults are tuned for
maximum speed: retrieval uses TF-IDF (instant, no model download / loading),
and answers come from the pre-written FAQ + retrieval-based extractive
generation. An optional LLM backend (Gemini / Ollama / OpenAI) can be enabled
via environment variables for richer natural-language responses.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
FAQ_DIR = DATA_DIR / "faq"
PROCESSED_DIR = DATA_DIR / "processed"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"

APP_DIR = PROJECT_ROOT / "app"
SRC_DIR = PROJECT_ROOT / "src"
TESTS_DIR = PROJECT_ROOT / "tests"

HANDBOOK_PATH = RAW_DIR / "college_handbook.json"
FAQ_PATH = FAQ_DIR / "new_student_faq.json"
CHUNKS_PATH = PROCESSED_DIR / "handbook_chunks.jsonl"
INDEX_PATH = VECTORSTORE_DIR / "tfidf_index.pkl"

# ---------------------------------------------------------------------------
# College identity
# ---------------------------------------------------------------------------
COLLEGE_NAME = "Geethanjali Institute of Science and Technology (GIST)"
COLLEGE_SHORT = "GIST"
COLLEGE_LOCATION = "Gangavaram (V), Kovur (M), S.P.S.R. Nellore District, Andhra Pradesh"
COLLEGE_WEBSITE = "http://gist.edu.in/"
COLLEGE_CODE = "GTNN"

PAGE_TITLE = f"{COLLEGE_SHORT} AI Administration Assistant"
PAGE_ICON = "🎓"

# ---------------------------------------------------------------------------
# Retrieval settings (fast TF-IDF)
# ---------------------------------------------------------------------------
CHUNK_MAX_CHARS = 450        # target maximum chars per chunk (facts stay atomic)
TOP_K_RETRIEVAL = 6          # number of handbook chunks to retrieve
FAQ_MATCH_THRESHOLD = 0.45   # minimum score to accept an FAQ match as the main answer
FAQ_CANDIDATE_THRESHOLD = 0.30  # recall threshold used when supplementing/merging FAQs
ANSWER_MIN_SCORE = 0.05      # minimum relevance to include a sentence in an answer

# ---------------------------------------------------------------------------
# Optional LLM backend (disabled by default -> instant local answers)
# ---------------------------------------------------------------------------
# LLM_BACKEND: "local" (default, fast, no network), "gemini", "ollama", "openai"
LLM_BACKEND = os.getenv("LLM_BACKEND", "local").lower()

# Gemini (Google Generative Language API)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

# Ollama (local, free)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# OpenAI (cloud)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "20"))

# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
STREAMLIT_PORT = 8501

# Ensure runtime directories exist
for _d in [RAW_DIR, FAQ_DIR, PROCESSED_DIR, VECTORSTORE_DIR]:
    _d.mkdir(parents=True, exist_ok=True)
