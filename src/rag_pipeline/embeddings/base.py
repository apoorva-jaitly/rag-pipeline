"""The embedding interface. Deliberately tiny: two methods.

Separating embed_documents from embed_query matters because some providers
use asymmetric embeddings (different instructions for queries vs passages),
and because the TF-IDF embedder must fit its vocabulary on documents first.
"""

from abc import ABC, abstractmethod

import numpy as np


class BaseEmbedder(ABC):
    """Turns text into fixed-size vectors."""

    @abstractmethod
    def embed_documents(self, texts: list) -> np.ndarray:
        """Embed a corpus. Shape: (len(texts), dim)."""

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query. Shape: (dim,)."""

    @staticmethod
    def normalize(matrix: np.ndarray) -> np.ndarray:
        """L2-normalize so that dot product equals cosine similarity."""
        norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms
