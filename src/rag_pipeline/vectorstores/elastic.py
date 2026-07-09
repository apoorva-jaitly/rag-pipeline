"""Elasticsearch dense-vector store using script_score cosine similarity.

Install: pip install elasticsearch
Start locally: docker run -p 9200:9200 -e discovery.type=single-node \
    -e xpack.security.enabled=false docker.elastic.co/elasticsearch/elasticsearch:8.13.0

This adapter mirrors a common production setup where the same Elasticsearch
cluster serves both keyword (BM25) and vector search, enabling hybrid
retrieval as a natural extension.
"""

import numpy as np

from rag_pipeline.chunking import Chunk
from rag_pipeline.vectorstores.base import BaseVectorStore, SearchResult


class ElasticsearchVectorStore(BaseVectorStore):
    def __init__(self, url: str = "http://localhost:9200", index: str = "rag-chunks"):
        try:
            from elasticsearch import Elasticsearch, helpers
        except ImportError as exc:
            raise ImportError(
                "elasticsearch is not installed. Run: pip install elasticsearch"
            ) from exc
        self._helpers = helpers
        self.client = Elasticsearch(url)
        self.index = index

    def _ensure_index(self, dim: int) -> None:
        if self.client.indices.exists(index=self.index):
            return
        self.client.indices.create(
            index=self.index,
            mappings={
                "properties": {
                    "text": {"type": "text"},
                    "metadata": {"type": "object", "enabled": False},
                    "vector": {"type": "dense_vector", "dims": dim},
                }
            },
        )

    def add(self, vectors: np.ndarray, chunks: list) -> None:
        self._ensure_index(dim=vectors.shape[1])
        actions = (
            {
                "_index": self.index,
                "_source": {
                    "text": chunk.text,
                    "metadata": chunk.metadata,
                    "vector": vector.tolist(),
                },
            }
            for vector, chunk in zip(vectors, chunks)
        )
        self._helpers.bulk(self.client, actions)
        self.client.indices.refresh(index=self.index)

    def search(self, query_vector: np.ndarray, top_k: int = 4) -> list:
        response = self.client.search(
            index=self.index,
            size=top_k,
            query={
                "script_score": {
                    "query": {"match_all": {}},
                    "script": {
                        # +1.0 keeps scores non-negative as Elasticsearch requires
                        "source": "cosineSimilarity(params.q, 'vector') + 1.0",
                        "params": {"q": query_vector.tolist()},
                    },
                }
            },
        )
        results = []
        for hit in response["hits"]["hits"]:
            source = hit["_source"]
            results.append(
                SearchResult(
                    chunk=Chunk(text=source["text"], metadata=source.get("metadata", {})),
                    score=float(hit["_score"]) - 1.0,
                )
            )
        return results

    def count(self) -> int:
        if not self.client.indices.exists(index=self.index):
            return 0
        return int(self.client.count(index=self.index)["count"])
