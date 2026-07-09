"""A provider-agnostic Retrieval Augmented Generation (RAG) pipeline.

Design goals:
1. Zero vendor lock-in. Embedders, vector stores, and LLMs are swappable
   behind small abstract interfaces, selected via environment variables.
2. Runs fully offline out of the box (TF-IDF embeddings, in-memory vector
   store, extractive answerer) so the pipeline is testable without API keys.
3. Production concerns are first-class: semantic caching for cost control,
   intent classification for routing, and latency instrumentation.
"""

from rag_pipeline.pipeline import RAGPipeline

__version__ = "1.0.0"
__all__ = ["RAGPipeline"]
