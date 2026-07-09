"""Central configuration, loaded from environment variables.

Every component of the pipeline is chosen here. This is the single file a
new user has to understand to reconfigure the whole system.
"""

import os
from dataclasses import dataclass, field


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default).strip()


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


@dataclass
class Config:
    """Runtime configuration for the RAG pipeline.

    Providers (all optional, offline defaults are used when unset):
        RAG_EMBEDDER      tfidf | sentence-transformers | openai
        RAG_VECTORSTORE   memory | elasticsearch
        RAG_LLM           extractive | openai | anthropic | ollama
    """

    # Provider selection
    embedder: str = field(default_factory=lambda: _env("RAG_EMBEDDER", "tfidf"))
    vectorstore: str = field(default_factory=lambda: _env("RAG_VECTORSTORE", "memory"))
    llm: str = field(default_factory=lambda: _env("RAG_LLM", "extractive"))

    # Chunking
    chunk_size: int = field(default_factory=lambda: _env_int("RAG_CHUNK_SIZE", 800))
    chunk_overlap: int = field(default_factory=lambda: _env_int("RAG_CHUNK_OVERLAP", 120))

    # Retrieval
    top_k: int = field(default_factory=lambda: _env_int("RAG_TOP_K", 4))
    min_score: float = field(default_factory=lambda: _env_float("RAG_MIN_SCORE", 0.05))

    # Semantic cache
    cache_enabled: bool = field(default_factory=lambda: _env("RAG_CACHE", "on") == "on")
    cache_threshold: float = field(default_factory=lambda: _env_float("RAG_CACHE_THRESHOLD", 0.95))
    cache_max_entries: int = field(default_factory=lambda: _env_int("RAG_CACHE_MAX", 512))

    # Model names (only used by the matching provider)
    openai_embed_model: str = field(default_factory=lambda: _env("OPENAI_EMBED_MODEL", "text-embedding-3-small"))
    openai_chat_model: str = field(default_factory=lambda: _env("OPENAI_CHAT_MODEL", "gpt-4o-mini"))
    anthropic_model: str = field(default_factory=lambda: _env("ANTHROPIC_MODEL", "claude-sonnet-4-5"))
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", "llama3.2"))
    ollama_host: str = field(default_factory=lambda: _env("OLLAMA_HOST", "http://localhost:11434"))
    st_model: str = field(default_factory=lambda: _env("ST_MODEL", "all-MiniLM-L6-v2"))

    # Elasticsearch (only used when RAG_VECTORSTORE=elasticsearch)
    es_url: str = field(default_factory=lambda: _env("ES_URL", "http://localhost:9200"))
    es_index: str = field(default_factory=lambda: _env("ES_INDEX", "rag-chunks"))

    # Persistence for the in-memory store
    index_path: str = field(default_factory=lambda: _env("RAG_INDEX_PATH", ".rag_index"))
