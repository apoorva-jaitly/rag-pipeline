"""OpenAI embeddings via the official SDK.

Install: pip install openai
Requires OPENAI_API_KEY in the environment.
"""

import numpy as np

from rag_pipeline.embeddings.base import BaseEmbedder


class OpenAIEmbedder(BaseEmbedder):
    def __init__(self, model: str = "text-embedding-3-small", batch_size: int = 128):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("openai is not installed. Run: pip install openai") from exc
        self.client = OpenAI()
        self.model = model
        self.batch_size = batch_size

    def embed_documents(self, texts: list) -> np.ndarray:
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = self.client.embeddings.create(model=self.model, input=batch)
            vectors.extend(item.embedding for item in response.data)
        return self.normalize(np.asarray(vectors, dtype=float))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]
