"""
Answer generation for the GIST College Administration AI Assistant.

Pipeline (in order of speed):
  1. FAQ match        -> instant, pre-written high-quality answer.
  2. Handbook retrieval -> extractive answer built from the best matching lines.
  3. Optional LLM      -> if configured (gemini / ollama / openai) and enabled,
                          rewrites the retrieved context into a natural answer.
                          Falls back to extractive on any error/timeout.

The default path (1 & 2) is pure-Python + scikit-learn and responds in a few
milliseconds with no network access and no model loading.
"""

from __future__ import annotations

import re
import time
from typing import Dict, List, Optional

from config.settings import (
    COLLEGE_NAME,
    COLLEGE_WEBSITE,
    LLM_BACKEND,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    LLM_TIMEOUT_SECONDS,
    ANSWER_MIN_SCORE,
)
from src.knowledge_base import FAQItem
from src.retriever import normalize_text, stem_word


# Words ignored when scoring sentence relevance.
_STOPWORDS = {
    "the", "is", "are", "was", "were", "a", "an", "of", "and", "in", "to", "for",
    "on", "with", "at", "by", "from", "or", "what", "who", "when", "where", "why",
    "how", "can", "could", "would", "should", "do", "does", "did", "have", "has",
    "had", "be", "been", "being", "i", "you", "we", "they", "he", "she", "it", "my",
    "your", "our", "their", "his", "her", "its", "me", "him", "them", "this",
    "that", "these", "those", "not", "no", "yes", "please", "tell", "me", "about",
    "give", "know", "want", "need", "any", "there", "their", "also", "much", "many",
    "college", "gist", "geethanjali", "institute", "science", "technology",
    "available", "provide", "provides", "provided", "offer", "offers", "offered",
    "details", "detail", "information", "info", "explain", "describe", "list",
    "kindly", "does", "did", "doing", "done",
}

# Domain words that are too broad to identify a topic on their own.
_GENERIC_TOPIC_WORDS = {
    "admission", "fee", "seat", "course", "timing", "time", "placement",
    "contact", "branch", "department", "facility",
}


def _terms(text: str) -> List[str]:
    words = re.findall(r"\w+", text.lower())
    return [w for w in words if len(w) > 1 and w not in _STOPWORDS]


def _topic_words(text: str) -> List[str]:
    """Normalised raw topic words (before stemming)."""
    return [
        w for w in re.findall(r"\w+", normalize_text(text))
        if len(w) > 1 and w not in _STOPWORDS
    ]


def _topic_tokens(text: str) -> List[str]:
    """Topic-bearing stems of a text (ignores question filler & college name).

    Domain spellings are normalised first ("Wi-Fi"/"wifi" -> "wi fi",
    "B.Tech" -> "btech", "M.Tech" -> "mtech") so handbook text and user
    questions tokenize identically.
    """
    return [stem_word(w) for w in _topic_words(text)]


class Answerer:
    """Turns a question + retrieved chunks/FAQ into a final answer."""

    def __init__(self, retriever, faq_matcher, faqs: List[FAQItem]):
        self.retriever = retriever
        self.faq_matcher = faq_matcher
        self.faqs = faqs
        self.llm_backend = LLM_BACKEND

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def answer(self, question: str, top_k: Optional[int] = None) -> Dict:
        start = time.perf_counter()
        question = (question or "").strip()
        if not question:
            return self._result(
                "Please type a question about GIST college — for example, "
                "\"What are the B.Tech admission requirements?\"",
                [], None, start,
            )

        hits = self.retriever.search(question, top_k=top_k or 6)

        # 1) FAQ match (instant, highest quality).
        faq_hit = self.faq_matcher.match(question)
        if faq_hit is not None:
            item, score = faq_hit
            answer, extra_sources = self._faq_with_supplement(question, item, hits)
            faq_source = {
                "title": f"FAQ — {item.category}",
                "url": "faq://new_student_faq",
                "similarity": round(score, 3),
            }
            return self._result(
                answer,
                [faq_source] + extra_sources,
                {"id": item.id, "category": item.category, "score": round(score, 3)},
                start,
                mode="faq" if not extra_sources else "faq+retrieval",
            )

        # 2) No FAQ match -> retrieve handbook chunks.
        if not hits:
            return self._result(
                "I couldn't find that information in the GIST handbook. "
                "Please contact the GIST Administration / Admission Office at "
                "9912445846 or geethanjali@gist.edu.in.",
                [],
                None,
                start,
                mode="not_found",
            )

        # 3) Generate the answer.
        if self.llm_backend != "local":
            llm_answer = self._try_llm(question, hits)
            if llm_answer:
                return self._result(
                    llm_answer,
                    self._sources_from_hits(hits),
                    None,
                    start,
                    mode="llm",
                )

        answer = self._extractive_answer(question, hits)
        if answer == self._not_found_message():
            return self._result(answer, [], None, start, mode="not_found")
        return self._result(
            answer,
            self._sources_from_hits(hits),
            None,
            start,
            mode="extractive",
        )

    # ------------------------------------------------------------------ #
    # FAQ + supplement (handles combined questions like "A and B")
    # ------------------------------------------------------------------ #
    def _faq_with_supplement(self, question: str, item: FAQItem,
                             hits: List[Dict]) -> tuple[str, List[Dict]]:
        """Return the FAQ answer, supplemented with retrieved lines for any
        query terms the FAQ answer didn't cover."""
        faq_tokens = set(_topic_tokens(f"{item.question} {item.answer}"))
        # Raw words are used to query the handbook retriever; their stems are
        # used to decide whether the FAQ answer already covers the topic.
        uncovered_raw: List[str] = []
        uncovered_stems: List[str] = []
        for raw in dict.fromkeys(_topic_words(question)):
            st = stem_word(raw)
            if st in faq_tokens or st in uncovered_stems:
                continue
            uncovered_raw.append(raw)
            uncovered_stems.append(st)

        if not uncovered_raw:
            return item.answer, []

        # Retrieve specifically for the uncovered terms (more reliable than
        # relying on the full-query hits, which may be dominated by FAQ topic).
        supp_hits = self.retriever.search(" ".join(uncovered_raw), top_k=5)
        pool = supp_hits or hits
        if not pool:
            return item.answer, []

        extra_lines = self._lines_for_terms(uncovered_stems, pool)
        if not extra_lines:
            return item.answer, []

        answer = item.answer + "\n\nAlso:\n" + "\n".join(f"• {l}" for l in extra_lines)
        # Add sources for chunks that actually supplied the extra lines.
        extra_sources = []
        seen = set()
        for h in pool:
            content_lower = h["content"].lower()
            raw_lines = [self._strip_category_prefix(l) for l in extra_lines]
            if any(line.lower() in content_lower for line in raw_lines):
                url = h.get("source_url", "")
                if url in seen:
                    continue
                seen.add(url)
                extra_sources.append({
                    "title": h.get("section", "Handbook"),
                    "url": url,
                    "similarity": h.get("similarity", 0.0),
                })
        return answer, extra_sources

    @staticmethod
    def _strip_category_prefix(line: str) -> str:
        if line.startswith("[Category"):
            return line.split("] ", 1)[-1]
        return line

    @classmethod
    def _lines_for_terms(cls, terms: List[str], hits: List[Dict]) -> List[str]:
        """Find up to 3 useful lines from retrieved chunks covering the terms."""
        candidates: List[Dict] = []
        seen = set()
        for hit_rank, hit in enumerate(hits):
            raw_lines = hit["content"].split("\n")
            category_label = ""
            # First line is the chunk's section heading, not a fact line.
            for raw in (raw_lines[1:] if len(raw_lines) > 1 else raw_lines):
                line = raw.strip()
                low = line.lower()
                # Track the active category heading (Category A / Category B).
                if "category a" in low:
                    category_label = "Category A"
                elif "category b" in low:
                    category_label = "Category B"

                line = line.lstrip("-•* ").strip()
                if not line or line.lower() in seen:
                    continue
                # Skip blockquote/intro noise and pure headings.
                if line.startswith(">") or line.startswith("#"):
                    continue
                if line.endswith(":"):
                    continue
                line_tokens = set(_topic_tokens(line))
                matched = [t for t in terms if t in line_tokens]
                if not matched:
                    continue
                seen.add(line.lower())
                # Prefer lines that cover more terms and carry concrete data.
                has_digit = any(ch.isdigit() for ch in line)
                score = len(matched) + (0.5 if has_digit else 0.0) + (0.1 / (hit_rank + 1))
                display = line
                if category_label and "category" not in line.lower():
                    display = f"[{category_label}] {line}"
                candidates.append({
                    "line": display,
                    "raw_line": line,
                    "score": score,
                    "order": (hit_rank, len(candidates)),
                })

        if not candidates:
            return []
        candidates.sort(key=lambda x: (-x["score"], x["order"]))
        top = candidates[:3]
        # Deduplicate by raw line (category context can make them look different).
        unique: List[Dict] = []
        seen_raw = set()
        for c in top:
            if c["raw_line"].lower() in seen_raw:
                continue
            seen_raw.add(c["raw_line"].lower())
            unique.append(c)
        unique.sort(key=lambda x: x["order"])
        return [c["line"] for c in unique]

    # ------------------------------------------------------------------ #
    # Answer construction
    # ------------------------------------------------------------------ #
    def _extractive_answer(self, question: str, hits: List[Dict]) -> str:
        q_terms = set(_topic_tokens(question))
        if not q_terms:
            return self._fallback_from_top_hit(question, hits)

        scored_lines: List[Dict] = []
        seen_lines = set()

        for hit_rank, hit in enumerate(hits):
            content = hit["content"]
            section = hit.get("section", "")
            lines = content.split("\n")
            category_label = ""
            # First line is the section heading.
            for raw in lines[1:] if len(lines) > 1 else lines:
                line = raw.strip()
                if not line:
                    continue
                # Track the active fee category heading (Category A / B).
                low_raw = line.lower()
                if "category a" in low_raw:
                    category_label = "Category A"
                elif "category b" in low_raw:
                    category_label = "Category B"

                line_clean = line.lstrip("-•* ").strip()
                if not line_clean:
                    continue
                # Skip heading / intro / blockquote noise, not facts.
                if line_clean.startswith((">", "#")) or line_clean.endswith(":"):
                    continue
                key = line_clean.lower()
                if key in seen_lines:
                    continue
                seen_lines.add(key)

                line_terms = set(_topic_tokens(line_clean))
                overlap = q_terms & line_terms
                if not overlap:
                    continue
                display = line_clean
                if category_label and "category" not in line_clean.lower():
                    display = f"[{category_label}] {line_clean}"
                # Score: overlap count, slightly boosted by earlier rank.
                score = len(overlap) + (0.1 * (1.0 / (hit_rank + 1)))
                scored_lines.append({
                    "line": display,
                    "score": score,
                    "overlap": len(overlap),
                    "matched": overlap,
                    "order": (hit_rank, len(scored_lines)),
                })

        if not scored_lines:
            return self._fallback_from_top_hit(question, hits)

        # Guard against answering on a generic domain word alone: for a
        # multi-word topic like "documents required for admission", matching
        # only "admission" (pure diploma admission line) should not be
        # presented as the answer. At least one *distinctive* query word must
        # appear in some matching line.
        distinctive = q_terms - _GENERIC_TOPIC_WORDS
        if len(q_terms) >= 2 and distinctive:
            matched_any = set()
            for item in scored_lines:
                matched_any |= item["matched"]
            if not (matched_any & distinctive):
                return self._not_found_message()

        # Most relevant line first (ties keep handbook order).
        top = scored_lines[:6]

        # Build a clean answer.
        body_lines = [t["line"] for t in top]

        # If the question looks like it wants a single fact (who/what/when/where),
        # prefer the single best line to avoid dumping unrelated info.
        q_lower = question.lower()
        single_fact = any(k in q_lower for k in ("who is", "who was", "when was",
                                                  "when is", "where is", "what is the",
                                                  "what is the code"))
        if single_fact and len(body_lines) > 2:
            best = max(top, key=lambda x: x["score"])
            body_lines = [best["line"]]

        answer = "Here is the information from the GIST college handbook:\n\n"
        answer += "\n".join(f"• {ln}" for ln in body_lines)
        answer += (
            "\n\n📌 For official confirmation, please contact the GIST "
            "Administration Office at 9912445846 or visit "
            f"{COLLEGE_WEBSITE}"
        )
        return answer

    @staticmethod
    def _not_found_message() -> str:
        return (
            "I couldn't find that information in the GIST handbook. "
            "Please contact the GIST Administration / Admission Office at "
            "9912445846 or geethanjali@gist.edu.in."
        )

    def _fallback_from_top_hit(self, question: str, hits: List[Dict]) -> str:
        """Used when no single handbook line shares a topic word with the query.

        If the user's topic matches a section heading itself (e.g. "history",
        "contact", "overview"), show that section's cleaned bullet lines;
        otherwise honestly say the handbook has no information on it.
        """
        q_terms = set(_topic_tokens(question))
        top = None
        for h in hits:
            heading = (h.get("content", "").split("\n") or [""])[0]
            if (q_terms & set(_topic_tokens(heading))) and h.get("similarity", 0.0) >= 0.05:
                top = h
                break
        if top is None:
            return self._not_found_message()

        lines = top["content"].split("\n")

        body: List[str] = []
        for raw in lines[1:]:
            line = raw.strip().lstrip("-•* ").strip()
            if not line or line.startswith((">", "#")) or line.endswith(":"):
                continue
            body.append(line)
            if len(body) >= 5:
                break
        if not body:
            return self._not_found_message()
        bullets = "\n".join(f"• {ln}" for ln in body)
        return (
            "Here is what I found in the GIST college handbook:\n\n"
            f"{bullets}\n\n"
            "📌 For official confirmation, please contact the GIST Administration "
            f"Office at 9912445846 or visit {COLLEGE_WEBSITE}"
        )

    @staticmethod
    def _sources_from_hits(hits: List[Dict]) -> List[Dict]:
        sources = []
        seen = set()
        for h in hits:
            url = h.get("source_url", "")
            if url in seen:
                continue
            seen.add(url)
            sources.append({
                "title": h.get("section", "Handbook"),
                "url": url,
                "similarity": h.get("similarity", 0.0),
            })
        return sources

    # ------------------------------------------------------------------ #
    # Optional LLM backends
    # ------------------------------------------------------------------ #
    def _try_llm(self, question: str, hits: List[Dict]) -> Optional[str]:
        context = "\n\n".join(
            f"[Source: {h.get('section', 'Handbook')}]\n{h['content']}"
            for h in hits
        )
        system = (
            f"You are the official AI Administration Assistant of {COLLEGE_NAME} (GIST). "
            "Answer ONLY using the provided handbook context. Be professional, polite, "
            "concise and accurate. Use bullet points where helpful. If the answer is not "
            "in the context, say so and suggest contacting the GIST office at 9912445846. "
            f"Official website: {COLLEGE_WEBSITE}."
        )
        user = f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"

        try:
            if self.llm_backend == "gemini":
                return self._gemini(system, user)
            if self.llm_backend == "ollama":
                return self._ollama(system, user)
            if self.llm_backend == "openai":
                return self._openai(system, user)
        except Exception:
            return None
        return None

    def _gemini(self, system: str, user: str) -> Optional[str]:
        if not GEMINI_API_KEY:
            return None
        import requests
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 600},
        }
        resp = requests.post(url, json=payload, timeout=LLM_TIMEOUT_SECONDS)
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    def _ollama(self, system: str, user: str) -> Optional[str]:
        try:
            import ollama
            client = ollama.Client(host=OLLAMA_BASE_URL, timeout=LLM_TIMEOUT_SECONDS)
            resp = client.chat(
                model=OLLAMA_MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                options={"temperature": 0.3},
            )
            return resp["message"]["content"].strip()
        except Exception:
            return None

    def _openai(self, system: str, user: str) -> Optional[str]:
        if not OPENAI_API_KEY:
            return None
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY, timeout=LLM_TIMEOUT_SECONDS)
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _result(answer: str, sources: List[Dict], faq: Optional[Dict],
                start: float, mode: str = "extractive") -> Dict:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "answer": answer,
            "sources": sources,
            "faq": faq,
            "mode": mode,
            "latency_ms": elapsed_ms,
        }
