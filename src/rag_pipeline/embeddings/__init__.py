"""Embedding providers. All implement the same two-method interface."""

from rag_pipeline.embeddings.base import BaseEmbedder


def get_embedder(config) -> BaseEmbedder:
    """Factory. Returns the embedder named in config.embedder."""
    name = config.embedder.lower()
    if name == "tfidf":
        from rag_pipeline.embeddings.tfidf import TfidfEmbedder
        return TfidfEmbedder()
    if name in ("sentence-transformers", "st"):
        from rag_pipeline.embeddings.st_embed import SentenceTransformerEmbedder
        return SentenceTransformerEmbedder(model_name=config.st_model)
    if name == "openai":
        from rag_pipeline.embeddings.openai_embed import OpenAIEmbedder
        return OpenAIEmbedder(model=config.openai_embed_model)
    raise ValueError(f"Unknown embedder: {config.embedder}")
