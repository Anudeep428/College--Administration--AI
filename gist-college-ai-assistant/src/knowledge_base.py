"""
Knowledge base builder for the GIST College Administration AI Assistant.

Responsibilities:
  * Load the college handbook JSON.
  * Split it into small, atomic chunks (one fact per entry, grouped to a
    target maximum size) so retrieval returns focused, accurate passages.
  * Load the pre-written new-student FAQ.

Design note: chunks never split a bullet/list entry in the middle, and every
chunk carries its section heading so retrieval always knows what topic it's
about.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict

from config.settings import (
    HANDBOOK_PATH,
    FAQ_PATH,
    CHUNKS_PATH,
    CHUNK_MAX_CHARS,
)


@dataclass
class Chunk:
    chunk_id: str
    section: str
    content: str
    source_url: str
    source_title: str
    char_count: int = 0

    def to_dict(self) -> Dict:
        return {
            "chunk_id": self.chunk_id,
            "section": self.section,
            "content": self.content,
            "source_url": self.source_url,
            "source_title": self.source_title,
            "char_count": self.char_count or len(self.content),
        }


@dataclass
class FAQItem:
    id: str
    category: str
    question: str
    answer: str


def _split_section_units(body: str) -> List[str]:
    """Split a section body into atomic units.

    Units are separated by blank lines. Within a block, each non-empty line is
    treated as an atomic unit (so a single bullet / list entry is never split
    mid-fact). Very long single lines are split at sentence boundaries.
    """
    units: List[str] = []
    for block in body.split("\n"):
        line = block.strip()
        if not line:
            continue
        if len(line) <= CHUNK_MAX_CHARS:
            units.append(line)
        else:
            # Split an over-long line at sentence boundaries.
            import re
            sentences = re.split(r"(?<=[.!?])\s+", line)
            buf = ""
            for sent in sentences:
                if len(buf) + len(sent) + 1 > CHUNK_MAX_CHARS and buf:
                    units.append(buf.strip())
                    buf = sent
                else:
                    buf = (buf + " " + sent).strip()
            if buf:
                units.append(buf.strip())
    return units


def _pack_units(units: List[str], heading: str, max_chars: int = CHUNK_MAX_CHARS) -> List[str]:
    """Greedily pack atomic units into chunks that stay under max_chars.

    Carries the most recent sub-headings (up to 2, e.g.
    "A. B.Tech ... Category A (...):" and "Branch-wise fee ...:") into the
    start of subsequent chunks so branch/fee lines keep their label context
    (Category A vs Category B, etc.).
    """
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0
    header_cost = len(heading) + 2  # heading + blank line separator
    recent_subs: List[str] = []

    def _is_subheading(line: str) -> bool:
        stripped = line.lstrip()
        return (
            line.endswith(":")
            and not stripped.startswith(("-", "•", "*"))
            and len(line) <= 120
        )

    def _prefix_lines() -> List[str]:
        lines = [heading]
        for s in recent_subs:
            if s not in current and s not in lines:
                lines.append(s)
        return lines

    def _flush() -> None:
        chunks.append("\n".join(_prefix_lines()) + "\n\n" + "\n".join(current))

    for unit in units:
        unit_len = len(unit) + 1  # newline
        sub_cost = sum(len(s) + 1 for s in recent_subs)
        if current and (header_cost + sub_cost + current_len + unit_len) > max_chars:
            _flush()
            current = []
            current_len = 0
        current.append(unit)
        current_len += unit_len
        if _is_subheading(unit):
            recent_subs = (recent_subs + [unit])[-2:]

    if current:
        _flush()
    return chunks


def build_chunks(handbook: Dict) -> List[Chunk]:
    """Split the handbook text into atomic, section-aware chunks."""
    text = handbook.get("text", "")
    handbook_title = handbook.get("title", "College Handbook")
    handbook_source = handbook.get("source", "gist_college_handbook")

    # Split into blocks by "## " section headings.
    blocks: List[List[str]] = []
    current: List[str] = []
    for line in text.strip().split("\n"):
        if line.startswith("## ") and current:
            blocks.append(current)
            current = []
        current.append(line)
    if current:
        blocks.append(current)

    chunks: List[Chunk] = []
    chunk_id = 0

    for block in blocks:
        heading = block[0].lstrip("# ").strip()
        body = "\n".join(block[1:]).strip()

        if not body:
            # Intro / title block (before the first "## " section).
            intro = heading
            if intro:
                chunk_id += 1
                chunks.append(Chunk(
                    chunk_id=f"hb_{chunk_id:04d}",
                    section="Introduction",
                    content=intro,
                    source_url=f"handbook://{handbook_source}/introduction",
                    source_title=f"{handbook_title} — Introduction",
                    char_count=len(intro),
                ))
            continue

        units = _split_section_units(body)
        packed = _pack_units(units, heading)

        for piece in packed:
            chunk_id += 1
            slug = (
                heading.lower()
                .replace(" ", "_")
                .replace("&", "and")
                .replace("(", "")
                .replace(")", "")
                .replace("–", "-")
                .replace("—", "-")
            )
            chunks.append(Chunk(
                chunk_id=f"hb_{chunk_id:04d}",
                section=heading,
                content=piece,
                source_url=f"handbook://{handbook_source}/{slug}",
                source_title=f"{handbook_title} — {heading}",
                char_count=len(piece),
            ))

    return chunks


def load_handbook() -> Dict:
    with open(HANDBOOK_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_faq() -> List[FAQItem]:
    if not FAQ_PATH.exists():
        return []
    with open(FAQ_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [
        FAQItem(
            id=item["id"],
            category=item.get("category", "General"),
            question=item["question"],
            answer=item["answer"],
        )
        for item in data.get("faq", [])
    ]


def get_knowledge_base() -> Dict[str, List]:
    """Build and return the chunks + FAQ, persisting chunks to disk."""
    handbook = load_handbook()
    chunks = build_chunks(handbook)
    faqs = load_faq()

    # Persist processed chunks for traceability / debugging.
    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")

    return {"chunks": chunks, "faqs": faqs}


if __name__ == "__main__":
    kb = get_knowledge_base()
    print(f"✅ Built {len(kb['chunks'])} handbook chunks and {len(kb['faqs'])} FAQ items.")
    for c in kb["chunks"]:
        first = c.content.splitlines()[0]
        print(f"  {c.chunk_id} | {c.char_count:4d} chars | {first[:70]}")
