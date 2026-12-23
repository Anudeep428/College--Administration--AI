"""
Fast retrieval layer for the GIST College Administration AI Assistant.

Uses scikit-learn TF-IDF + cosine similarity:
  * No neural model download / loading  -> instant startup
  * Query -> answer latency is a few milliseconds -> zero lag

Provides two matchers:
  * `ChunkRetriever`  — searches the handbook chunks.
  * `FaqMatcher`      — finds the best pre-written new-student FAQ match.
"""

from __future__ import annotations

import re
from typing import List, Dict, Optional, Tuple

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config.settings import FAQ_MATCH_THRESHOLD, TOP_K_RETRIEVAL
from src.knowledge_base import Chunk, FAQItem

_WORD_RE = re.compile(r"(?u)\b\w\w+\b")

# Generic question filler words that carry no topic signal. They are ignored
# when comparing the user's question with FAQ questions / answers so that
# wording like "provide / available / offer" cannot outvote the real topic.
_GENERIC_WORDS = {
    "available", "provide", "provides", "provided", "offer", "offers",
    "offered", "details", "detail", "information", "info", "explain",
    "describe", "list", "know", "want", "need", "tell", "give", "please",
    "kindly", "exactly", "does", "did", "doing", "done",
}
_ALL_STOPWORDS = set(ENGLISH_STOP_WORDS) | _GENERIC_WORDS


def _normalize_phrase(text: str) -> str:
    """Lowercase and strip punctuation for phrase containment checks."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", text.lower())).strip()


def stem_word(word: str) -> str:
    """Tiny, fast English stemmer good enough for FAQ/handbook matching.

    Examples: hostels -> hostel, facilities -> facility, buses -> bus,
    courses -> course, admissions -> admission, offered -> offer.
    """
    w = word.lower()
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 4 and w.endswith(("ses", "xes", "zes", "ches", "shes")):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    if len(w) > 3 and w.endswith("e"):
        # Normalise silent-e forms: "course" -> "cours", "provide" -> "provid"
        # only when a suffix was stripped above; keep plain words intact.
        pass
    return w


def content_tokens(text: str) -> List[str]:
    """Stemmed, stop-word-free tokens used for FAQ similarity & coverage."""
    text = normalize_text(text)
    return [
        stem_word(t)
        for t in _WORD_RE.findall(text)
        if t not in _ALL_STOPWORDS
    ]


def normalize_text(text: str) -> str:
    """Lowercase and normalise domain spellings before tokenisation.

    * "Wi-Fi" / "wifi"  -> "wi fi"   (matches handbook "Wi-Fi-enabled campus")
    * "B.Tech" / "BTech" -> "btech"  (kept distinct from "M.Tech")
    * "M.Tech" / "MTech" -> "mtech"
    """
    text = text.lower()
    text = re.sub(r"\bwi[\s\-]?fi\b", "wi fi", text)
    text = re.sub(r"\bb\.?\s?tech\b", "btech", text)
    text = re.sub(r"\bm\.?\s?tech\b", "mtech", text)
    return text


class ChunkRetriever:
    """TF-IDF retrieval over handbook chunks."""

    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            tokenizer=content_tokens,
            lowercase=False,
            token_pattern=None,
            sublinear_tf=True,
        )
        self.matrix = self.vectorizer.fit_transform([c.content for c in chunks])

    def search(self, query: str, top_k: int = TOP_K_RETRIEVAL) -> List[Dict]:
        """Return the top-k most relevant chunks for the query."""
        if not self.chunks:
            return []
        try:
            q_vec = self.vectorizer.transform([query])
        except Exception:
            return []
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        order = scores.argsort()[::-1]

        results: List[Dict] = []
        for idx in order[:top_k]:
            score = float(scores[idx])
            if score <= 0:
                continue
            c = self.chunks[int(idx)]
            results.append({
                "id": c.chunk_id,
                "content": c.content,
                "section": c.section,
                "source_title": c.source_title,
                "source_url": c.source_url,
                "similarity": round(score, 4),
            })
        return results


class FaqMatcher:
    """TF-IDF matching over pre-written FAQ questions with a phrase boost.

    * Cosine similarity over word 1-2 gram TF-IDF.
    * Phrase boost: if the user's question (normalised) is contained in an FAQ
      question, or vice versa, that FAQ gets a strong boost. This makes short,
      exact questions like "What is GIST college?" match the right FAQ even
      when the FAQ wording is longer.
    """

    PHRASE_BOOST = 0.95
    COVERAGE_WEIGHT = 0.55  # weight of IDF-weighted query coverage in the blend

    def __init__(self, faqs: List[FAQItem]):
        self.faqs = faqs
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            tokenizer=content_tokens,
            lowercase=False,
            token_pattern=None,
            sublinear_tf=True,
        )
        # Index the question together with its answer, so a specific query
        # like "HOD of CSE" matches the general HOD FAQ whose *answer* names
        # every department HOD, not only FAQs whose question happens to
        # mention the exact words.
        docs = [f"{f.question} {f.answer}" for f in faqs]
        self.matrix = self.vectorizer.fit_transform(docs)
        self._faq_phrases = [_normalize_phrase(f.question) for f in faqs]
        self._faq_tokens = [
            set(content_tokens(f"{f.question} {f.answer}")) for f in faqs
        ]
        names = self.vectorizer.get_feature_names_out()
        idf = self.vectorizer.idf_
        self._idf = {
            str(n): float(w) for n, w in zip(names, idf) if " " not in str(n)
        }
        self._max_idf = max(self._idf.values()) if self._idf else 1.0

    def _coverage(self, query_tokens: set) -> List[float]:
        """IDF-weighted fraction of the query's content words in each FAQ.

        Rare, distinctive query words (e.g. "lateral", "hostel") count far
        more than generic ones (e.g. "gist", "offer"), so the FAQ that shares
        the specific topic wins over one that only shares boilerplate.
        """
        if not query_tokens:
            return [0.0] * len(self.faqs)
        weights = {t: self._idf.get(t, self._max_idf) for t in query_tokens}
        total = sum(weights.values())
        if total <= 0:
            return [0.0] * len(self.faqs)
        return [
            sum(w for t, w in weights.items() if t in tokens) / total
            for tokens in self._faq_tokens
        ]

    def _scores(self, query: str) -> "list[float]":
        q_vec = self.vectorizer.transform([query])
        cos = cosine_similarity(q_vec, self.matrix).flatten()
        coverage = self._coverage(set(content_tokens(query)))
        w = self.COVERAGE_WEIGHT
        scores = cos.copy()
        for i in range(len(scores)):
            blended = (1.0 - w) * float(cos[i]) + w * coverage[i]
            scores[i] = max(float(cos[i]), blended)
        q_norm = _normalize_phrase(query)
        q_words = len(q_norm.split())
        if q_words >= 2:
            for i, faq_phrase in enumerate(self._faq_phrases):
                if not faq_phrase:
                    continue
                # Exact phrase contained in FAQ question -> strong match.
                if q_norm in faq_phrase:
                    scores[i] = max(float(scores[i]), self.PHRASE_BOOST)
                # FAQ question fully contained in user query -> also strong.
                elif faq_phrase in q_norm:
                    scores[i] = max(float(scores[i]), self.PHRASE_BOOST - 0.05)
        return scores

    def match(self, query: str) -> Optional[Tuple[FAQItem, float]]:
        """Return the best FAQ match if its score meets the threshold."""
        if not self.faqs:
            return None
        try:
            scores = self._scores(query)
        except Exception:
            return None
        best_idx = int(scores.argmax())
        best_score = float(scores[best_idx])
        if best_score >= FAQ_MATCH_THRESHOLD:
            return self.faqs[best_idx], best_score
        return None

    def top_matches(self, query: str, top_k: int = 5) -> List[Tuple[FAQItem, float]]:
        if not self.faqs:
            return []
        try:
            scores = self._scores(query)
        except Exception:
            return []
        order = scores.argsort()[::-1][:top_k]
        return [(self.faqs[int(i)], float(scores[int(i)])) for i in order]
