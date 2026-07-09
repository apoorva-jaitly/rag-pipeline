"""In-memory vector store with cosine similarity by brute-force matrix math.

For corpora up to roughly a hundred thousand chunks, a single normalized
matrix multiply is fast (sub-millisecond to a few ms) and needs no server.
This is the honest engineering answer at small scale: an approximate
nearest neighbor index (FAISS, HNSW) only pays off when brute force stops
being effectively free.

Persistence is a .npz file for vectors plus a JSON lines file for chunks.
"""

import json
from pathlib import Path

import numpy as np

from rag_pipeline.chunking import Chunk
from rag_pipeline.vectorstores.base import BaseVectorStore, SearchResult


class InMemoryVectorStore(BaseVectorStore):
    def __init__(self):
        self.vectors = None  # (n, dim), L2-normalized
        self.chunks = []

    def add(self, vectors: np.ndarray, chunks: list) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("vectors and chunks must have equal length")
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])
        self.chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, top_k: int = 4) -> list:
        if self.vectors is None or len(self.chunks) == 0:
            return []
        scores = self.vectors @ query_vector  # cosine similarity (inputs normalized)
        top_k = min(top_k, len(scores))
        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [SearchResult(chunk=self.chunks[i], score=float(scores[i])) for i in top_idx]

    def count(self) -> int:
        return len(self.chunks)

    def save(self, directory) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if self.vectors is not None:
            np.savez_compressed(directory / "vectors.npz", vectors=self.vectors)
        with open(directory / "chunks.jsonl", "w", encoding="utf-8") as fh:
            for chunk in self.chunks:
                fh.write(json.dumps({"text": chunk.text, "metadata": chunk.metadata}) + "\n")

    def load(self, directory) -> None:
        directory = Path(directory)
        vec_path = directory / "vectors.npz"
        chunk_path = directory / "chunks.jsonl"
        if not vec_path.exists() or not chunk_path.exists():
            raise FileNotFoundError(f"No saved index in {directory}. Run ingest first.")
        self.vectors = np.load(vec_path)["vectors"]
        self.chunks = []
        with open(chunk_path, encoding="utf-8") as fh:
            for line in fh:
                record = json.loads(line)
                self.chunks.append(Chunk(text=record["text"], metadata=record["metadata"]))
