# 🎓 GIST College Administration AI Assistant

A fast, professional **Retrieval-Augmented Generation (RAG)** assistant for
**Geethanjali Institute of Science and Technology (GIST)**, Gangavaram (V),
Kovur (M), S.P.S.R. Nellore District, Andhra Pradesh.

Built for students, parents, faculty, and staff — answers questions about
admissions, courses, fees, placements, leadership, timings, facilities, and
more — **instantly, with zero lag**.

---

## ⚡ Why it's fast

| Layer | Technique | Latency |
|-------|-----------|---------|
| FAQ match | TF-IDF over ~40 pre-written new-student Q&A | ~1–3 ms |
| Handbook retrieval | TF-IDF (word 1–2 gram) + cosine similarity | ~2–5 ms |
| Answer generation | Extractive (no heavy model), optional LLM | ~1–5 ms |
| Startup | No neural model download / loading | instant |

The default path uses **pure Python + scikit-learn** — no GPU, no model
download, no network. An optional LLM backend (Gemini / Ollama / OpenAI) can
be enabled via `.env` for rewritable natural-language answers.

---

## 📁 Project structure

```
gist-college-ai-assistant/
├── run.py                      # CLI entry point (ui / chat / ask / kb)
├── requirements.txt
├── .env.example                # optional LLM configuration
├── .streamlit/config.toml      # Streamlit theme
├── config/
│   └── settings.py             # paths, college info, retrieval + LLM settings
├── data/
│   ├── raw/college_handbook.json   # full GIST handbook knowledge base
│   ├── faq/new_student_faq.json    # ~40 pre-prepared new-student Q&A
│   └── processed/                  # generated chunks (auto-created)
├── src/
│   ├── knowledge_base.py       # loads handbook -> atomic chunks + FAQ
│   ├── retriever.py            # TF-IDF ChunkRetriever + FaqMatcher
│   ├── answerer.py             # FAQ -> extractive -> optional LLM
│   └── assistant.py            # CollegeAssistant orchestrator + CLI
├── app/
│   └── streamlit_app.py        # professional pro-chat web UI
└── tests/
    └── test_assistant.py       # 20 automated tests (facts + speed)
```

---

## 🚀 Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the web UI
python run.py ui

# 3. Or use the terminal
python run.py ask "What is the 2025-26 B.Tech CSE fee?"
python run.py chat
python run.py kb        # show knowledge base summary
```

---

## 🧠 How the RAG pipeline works

```
User question
      │
      ▼
┌─────────────────┐   match?   ┌──────────────────────────────┐
│  FaqMatcher      │──────────▶│ Return pre-written answer     │ (instant)
│  (TF-IDF on FAQ  │           │ (+ retrieved lines for any    │
│   Q + A, stems)  │           │  part the FAQ didn't cover)   │
└────────┬────────┘           └──────────────────────────────┘
         │ no
         ▼
┌─────────────────┐   top-k    ┌──────────────────────────┐
│  ChunkRetriever  │──────────▶│ Retrieve handbook chunks  │
│  (TF-IDF, stems) │           └────────────┬─────────────┘
└─────────────────┘                        │
                                           ▼
                              ┌──────────────────────────┐
                              │  Answerer                 │
                              │  • line-level extractive  │
                              │  • optional LLM rewrite   │
                              └────────────┬─────────────┘
                                           ▼
                                   Answer + sources
```

**Matching notes**

- FAQ questions **and answers** are indexed, using stemmed tokens — so
  "Does GIST have wifi?" / "HOD of CSE" find the right FAQ even when the
  wording differs (e.g. "Wi-Fi-enabled", "Heads of Departments").
- An FAQ answer is automatically **supplemented with handbook lines** for any
  topic words the FAQ didn't cover — e.g. "Does GIST have hostels and
  transport?" returns both.
- Combined questions like "2025–26 B.Tech CSE fee **and** highest placement
  package" return both facts with `[Category A]` / `[Category B]` labels.
- If a topic is genuinely absent from the handbook (e.g. scholarships), the
  assistant says so and shares the official contact details instead of
  guessing.

---

## 📚 Knowledge base coverage

- **Institutional overview & history** — established 2008, Ushodaya Educational
  Society, JNTUA affiliation, AICTE approval, UGC autonomy (2022–23 to 2031–32),
  NAAC 'A' Grade (Cycle I), NBA (ECE, EEE, ME), EAPCET code **GTNN**
- **Contact & location** — full address, phones, emails, website
- **Timings** — campus, office, classes, library, holidays
- **Courses & intake (2025–26)** — 7 B.Tech branches (1056 seats), 5 diplomas,
  M.Tech CSE (~18 seats)
- **Fee structure** — Category A & B historic fees 2013–14 → 2025–26, diploma
  fees, total course fee estimates
- **Admissions & eligibility** — B.Tech, lateral entry, diploma, M.Tech
- **Leadership & faculty** — Principal, Director, Secretary, PIOs, HODs, faculty
- **Placements** — highest ~₹7 LPA, average ₹3–5 LPA, top recruiters
- **Facilities** — hostels, transport, library, Wi-Fi, ATAL Incubation Centre,
  auditorium, gym, medical, Divyangjan-friendly infrastructure

---

## 🔧 Optional LLM mode

Copy `.env.example` to `.env` and set:

```env
LLM_BACKEND=gemini
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-1.5-flash
```

or `LLM_BACKEND=ollama` / `openai`. If the LLM fails or times out, the
assistant automatically falls back to the fast extractive answer.

---

## ✅ Tests

```bash
python tests/test_assistant.py
```

Covers 20 checks: key facts (founder, principal, fees, placements, timings,
etc.) and latency (every answer must be well under 1 second).

---

## 🛠️ Technology stack

- **Python 3.10+**
- **Streamlit** — pro-chat web UI
- **scikit-learn** — TF-IDF vectorizer + cosine similarity
- **numPy** — fast array operations
- **requests** — optional Gemini/OpenAI LLM calls

---

## 📄 License

Educational project. College information is provided as-is; always verify
official details with the GIST administration office (**9912445846**,
`geethanjali@gist.edu.in`).
