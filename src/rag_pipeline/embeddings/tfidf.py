"""A dependency-free TF-IDF embedder built on hashed n-grams.

Why this exists: it makes the entire pipeline runnable and testable with no
API keys, no model downloads, and no network. It also makes the mechanics
that neural embedders hide (tokenization, term weighting, and vector
normalization) visible and debuggable in plain Python.

Uses the hashing trick (fixed 4096-dim space) so query-time embedding does
not need the full vocabulary, only the document frequency table.
"""

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from rag_pipeline.embeddings.base import BaseEmbedder

_TOKEN = re.compile(r"[a-z0-9]+")
DIM = 4096


def _tokenize(text: str) -> list:
    words = _TOKEN.findall(text.lower())
    bigrams = [f"{a}_{b}" for a, b in zip(words, words[1:])]
    return words + bigrams


def _bucket(token: str) -> int:
    digest = hashlib.md5(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % DIM


class TfidfEmbedder(BaseEmbedder):
    """Hashed TF-IDF vectors. Fit happens implicitly in embed_documents."""

    def __init__(self):
        self.doc_freq = np.zeros(DIM)
        self.num_docs = 0

    def _tf_vector(self, text: str) -> np.ndarray:
        vec = np.zeros(DIM)
        tokens = _tokenize(text)
        for token in tokens:
            vec[_bucket(token)] += 1.0
        if tokens:
            vec = np.log1p(vec)  # dampen very frequent terms
        return vec

    def embed_documents(self, texts: list) -> np.ndarray:
        tf_rows = np.stack([self._tf_vector(t) for t in texts]) if texts else np.zeros((0, DIM))
        self.doc_freq = (tf_rows > 0).sum(axis=0).astype(float)
        self.num_docs = len(texts)
        idf = self._idf()
        return self.normalize(tf_rows * idf)

    def embed_query(self, text: str) -> np.ndarray:
        vec = self._tf_vector(text) * self._idf()
        return self.normalize(vec[None, :])[0]

    def _idf(self) -> np.ndarray:
        n = max(self.num_docs, 1)
        return np.log((1 + n) / (1 + self.doc_freq)) + 1.0

    # Persistence so a saved index can answer queries in a new process.
    def save(self, directory) -> None:
        path = Path(directory) / "tfidf_state.json"
        path.write_text(json.dumps({"num_docs": self.num_docs, "doc_freq": self.doc_freq.tolist()}))

    def load(self, directory) -> None:
        path = Path(directory) / "tfidf_state.json"
        if path.exists():
            state = json.loads(path.read_text())
            self.num_docs = state["num_docs"]
            self.doc_freq = np.array(state["doc_freq"])
