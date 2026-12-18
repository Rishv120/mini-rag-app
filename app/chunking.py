"""Token-window chunking with overlap.

Tokens are approximated by whitespace-separated words * 1.3 (rough but
dependency-free). Chunks prefer paragraph boundaries: we split into words but
track the section heading (last markdown/ALLCAPS-ish heading seen) for metadata.
"""
import re
from dataclasses import dataclass

WORDS_PER_TOKEN = 1 / 1.3
HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*\S)\s*$")

@dataclass
class Chunk:
    text: str
    position: int
    section: str

def approx_tokens(text: str) -> int:
    return int(len(text.split()) * 1.3)

def chunk_text(text: str, chunk_tokens: int = 1000, overlap_pct: int = 12) -> list[Chunk]:
    if chunk_tokens < 50:
        raise ValueError("chunk_tokens too small")
    if not 0 <= overlap_pct < 50:
        raise ValueError("overlap_pct must be in [0, 50)")
    size = max(1, int(chunk_tokens * WORDS_PER_TOKEN))
    overlap = int(size * overlap_pct / 100)
    step = max(1, size - overlap)

    words, sections = [], []
    current = "Introduction"
    for line in text.splitlines():
        m = HEADING_RE.match(line)
        if m:
            current = m.group(2)
        for w in line.split():
            words.append(w)
            sections.append(current)

    chunks, pos, i = [], 0, 0
    while i < len(words):
        window = words[i : i + size]
        if not window:
            break
        chunks.append(Chunk(" ".join(window), pos, sections[i]))
        pos += 1
        if i + size >= len(words):
            break
        i += step
    return chunks
