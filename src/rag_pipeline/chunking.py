"""Text chunking with overlap.

Strategy: split on paragraph boundaries first, then fall back to sentence
boundaries, and only split mid-text as a last resort. Overlap between
consecutive chunks preserves context that would otherwise be lost at
chunk boundaries, which measurably improves retrieval recall.
"""

import re
from dataclasses import dataclass, field

from rag_pipeline.documents import Document

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    """A retrievable unit of text with provenance metadata."""

    text: str
    metadata: dict = field(default_factory=dict)

    @property
    def source(self) -> str:
        return self.metadata.get("source", "unknown")


def _split_long_text(text: str, chunk_size: int) -> list:
    """Split a paragraph that is longer than chunk_size on sentence boundaries."""
    sentences = _SENTENCE_END.split(text)
    parts = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > chunk_size:
            parts.append(current.strip())
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current.strip():
        parts.append(current.strip())
    return parts


def chunk_document(doc: Document, chunk_size: int = 800, overlap: int = 120) -> list:
    """Chunk one document into overlapping, paragraph-aware pieces."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", doc.text) if p.strip()]

    pieces = []
    buffer = ""
    for para in paragraphs:
        if len(para) > chunk_size:
            if buffer:
                pieces.append(buffer)
                buffer = ""
            pieces.extend(_split_long_text(para, chunk_size))
        elif len(buffer) + len(para) + 2 > chunk_size:
            pieces.append(buffer)
            buffer = para
        else:
            buffer = f"{buffer}\n\n{para}".strip()
    if buffer:
        pieces.append(buffer)

    chunks = []
    for i, piece in enumerate(pieces):
        text = piece
        if overlap and i > 0:
            tail = pieces[i - 1][-overlap:]
            text = f"{tail} {piece}"
        chunks.append(
            Chunk(
                text=text,
                metadata={**doc.metadata, "chunk_index": i, "total_chunks": len(pieces)},
            )
        )
    return chunks
