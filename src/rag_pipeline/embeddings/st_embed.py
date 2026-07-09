"""Sentence-Transformers embedder. Local neural embeddings, no API cost.

Install: pip install sentence-transformers
"""

import numpy as np

from rag_pipeline.embeddings.base import BaseEmbedder


class SentenceTransformerEmbedder(BaseEmbedder):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Run: pip install sentence-transformers"
            ) from exc
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list) -> np.ndarray:
        vectors = self.model.encode(texts, show_progress_bar=False)
        return self.normalize(np.asarray(vectors, dtype=float))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]
