"""Section-aware chunking with overlap.

Token counts are estimated (1 token ~ 0.75 words) so we don't need a tokenizer
dependency. Good enough for sizing chunks; exact counts are not required.
"""
import re

WORDS_PER_TOKEN = 0.75


def est_tokens(text: str) -> int:
    return int(len(text.split()) / WORDS_PER_TOKEN)


def split_sections(text: str):
    """Split on markdown-style headings. Returns [(section_title, body)]."""
    sections = []
    title = "Introduction"
    buf: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^\s{0,3}#{1,6}\s+(.*\S)\s*$", line)
        if m:
            body = "\n".join(buf).strip()
            if body:
                sections.append((title, body))
            title = m.group(1)
            buf = []
        else:
            buf.append(line)
    body = "\n".join(buf).strip()
    if body:
        sections.append((title, body))
    return sections


def chunk_text(text: str, chunk_tokens: int = 900, overlap_pct: float = 0.12):
    """Return a list of {section, position, text}.

    Default: ~900 tokens per chunk with 12% overlap (spec: 800-1200 tokens,
    10-15% overlap). Chunks never cross a section boundary.
    """
    size = max(20, int(chunk_tokens * WORDS_PER_TOKEN))  # in words
    overlap = int(size * overlap_pct)
    step = max(1, size - overlap)

    chunks = []
    position = 0
    for title, body in split_sections(text):
        words = body.split()
        start = 0
        while start < len(words):
            piece = words[start:start + size]
            chunks.append({"section": title, "position": position, "text": " ".join(piece)})
            position += 1
            if start + size >= len(words):
                break
            start += step
    return chunks
