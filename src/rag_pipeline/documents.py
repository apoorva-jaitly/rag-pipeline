"""Document loading. Plain text and Markdown files are supported by design.

Keeping the loader intentionally small makes the ingestion path easy to
reason about. PDF or HTML support can be added as new loader functions
without touching the rest of the pipeline.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

SUPPORTED_EXTENSIONS = {".txt", ".md", ".rst", ".py", ".json", ".yaml", ".yml"}


@dataclass
class Document:
    """A raw source document before chunking."""

    text: str
    metadata: dict = field(default_factory=dict)


def load_path(path) -> Iterator[Document]:
    """Yield Documents from a file or every supported file under a directory."""
    p = Path(path)
    if p.is_file():
        files = [p]
    elif p.is_dir():
        files = sorted(f for f in p.rglob("*") if f.suffix.lower() in SUPPORTED_EXTENSIONS)
    else:
        raise FileNotFoundError(f"No such file or directory: {p}")

    for f in files:
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if text.strip():
            yield Document(text=text, metadata={"source": str(f)})
