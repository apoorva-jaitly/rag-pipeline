"""Semantic query cache.

Exact-string caches miss on trivially rephrased questions ("reset my
password" vs "how do I reset my password?"). A semantic cache compares
query embeddings instead: if a new query's cosine similarity to a cached
query exceeds a high threshold, the cached answer is returned and the LLM
call is skipped entirely.

In production this is one of the highest-leverage cost optimizations for
RAG systems, because real user traffic is heavily repetitive. It also cuts
p50 latency to near zero for cache hits since no model is invoked.

Eviction is FIFO with a fixed capacity, which keeps the implementation
obviously correct. An LRU or TTL policy is a natural extension.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


@dataclass
class SemanticCache:
    threshold: float = 0.95
    max_entries: int = 512
    _vectors: list = field(default_factory=list)
    _answers: list = field(default_factory=list)
    stats: CacheStats = field(default_factory=CacheStats)

    def get(self, query_vector: np.ndarray):
        """Return a cached answer if a semantically near-identical query exists."""
        if self._vectors:
            matrix = np.stack(self._vectors)
            scores = matrix @ query_vector
            best = int(np.argmax(scores))
            if scores[best] >= self.threshold:
                self.stats.hits += 1
                return self._answers[best]
        self.stats.misses += 1
        return None

    def put(self, query_vector: np.ndarray, answer: str) -> None:
        if len(self._vectors) >= self.max_entries:
            self._vectors.pop(0)
            self._answers.pop(0)
        self._vectors.append(query_vector)
        self._answers.append(answer)
