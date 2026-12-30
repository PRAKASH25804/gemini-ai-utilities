"""Split long text into overlapping chunks for LLM prompts / RAG indexing.

Paragraph-aware: whole paragraphs are packed into a chunk where they fit,
oversized paragraphs fall back to sentence boundaries, and only a single
sentence longer than ``max_chars`` is hard-split. Consecutive chunks share
``overlap_chars`` of trailing context so a fact split across a boundary is
still retrievable from at least one chunk.
"""
from __future__ import annotations

import re

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _hard_split(text: str, max_chars: int) -> list[str]:
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


def _units(text: str, max_chars: int) -> list[str]:
    """Break text into pieces no longer than max_chars, preferring paragraphs."""
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= max_chars:
            units.append(paragraph)
            continue
        for sentence in _SENTENCE_RE.split(paragraph):
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) <= max_chars:
                units.append(sentence)
            else:
                units.extend(_hard_split(sentence, max_chars))
    return units


def split_into_chunks(
    text: str, max_chars: int = 1200, overlap_chars: int = 150
) -> list[str]:
    """Return overlapping chunks of at most roughly ``max_chars`` each.

    Chunks after the first are prefixed with up to ``overlap_chars`` taken
    from the end of the previous chunk (cut at a word boundary), so their
    total length can exceed ``max_chars`` by that overlap.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap_chars < max_chars:
        raise ValueError("overlap_chars must be >= 0 and < max_chars")
    if not text or not text.strip():
        return []

    chunks: list[str] = []
    current = ""
    for unit in _units(text, max_chars):
        candidate = f"{current}\n\n{unit}" if current else unit
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current)
            current = unit
    if current:
        chunks.append(current)

    if overlap_chars == 0 or len(chunks) < 2:
        return chunks

    overlapped = [chunks[0]]
    for previous, chunk in zip(chunks, chunks[1:]):
        tail = previous[-overlap_chars:]
        # Start the overlap at a word boundary to avoid a cut-off word.
        space = tail.find(" ")
        if space != -1:
            tail = tail[space + 1 :]
        overlapped.append(f"{tail}\n\n{chunk}" if tail else chunk)
    return overlapped


if __name__ == "__main__":
    sample = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(6))
    for index, chunk in enumerate(split_into_chunks(sample, max_chars=300)):
        print(f"--- chunk {index} ({len(chunk)} chars) ---")
        print(chunk[:120], "...")
