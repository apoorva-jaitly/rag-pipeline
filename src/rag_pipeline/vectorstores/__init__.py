"""Vector store providers. All implement the same add/search/persist interface."""

from rag_pipeline.vectorstores.base import BaseVectorStore, SearchResult


def get_vectorstore(config) -> BaseVectorStore:
    """Factory. Returns the vector store named in config.vectorstore."""
    name = config.vectorstore.lower()
    if name == "memory":
        from rag_pipeline.vectorstores.memory import InMemoryVectorStore
        return InMemoryVectorStore()
    if name in ("elasticsearch", "es"):
        from rag_pipeline.vectorstores.elastic import ElasticsearchVectorStore
        return ElasticsearchVectorStore(url=config.es_url, index=config.es_index)
    raise ValueError(f"Unknown vector store: {config.vectorstore}")


__all__ = ["BaseVectorStore", "SearchResult", "get_vectorstore"]
