"""The vector store interface."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from rag_pipeline.chunking import Chunk


@dataclass
class SearchResult:
    """A retrieved chunk plus its similarity score in [0, 1]."""

    chunk: Chunk
    score: float


class BaseVectorStore(ABC):
    """Stores (vector, chunk) pairs and answers nearest-neighbor queries."""

    @abstractmethod
    def add(self, vectors: np.ndarray, chunks: list) -> None: ...

    @abstractmethod
    def search(self, query_vector: np.ndarray, top_k: int = 4) -> list: ...

    @abstractmethod
    def count(self) -> int: ...

    def save(self, directory) -> None:  # optional
        pass

    def load(self, directory) -> None:  # optional
        pass
