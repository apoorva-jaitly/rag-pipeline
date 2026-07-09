import numpy as np

from rag_pipeline.config import Config
from rag_pipeline.pipeline import RAGPipeline


def offline_config(tmp_path, **overrides):
    cfg = Config()
    cfg.embedder = "tfidf"
    cfg.vectorstore = "memory"
    cfg.llm = "extractive"
    cfg.index_path = str(tmp_path / "index")
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def make_corpus(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "auth.md").write_text(
        "# Authentication\n\n"
        "Password resets are handled through the SSO portal. "
        "Users must verify their email before a reset link is issued.\n\n"
        "SAML assertions expire after five minutes by default."
    )
    (docs / "deploy.md").write_text(
        "# Deployments\n\n"
        "Deployments run through the CI pipeline. "
        "Rollbacks are triggered automatically when the error rate exceeds two percent."
    )
    return docs


def test_ingest_and_query_end_to_end(tmp_path):
    pipeline = RAGPipeline(offline_config(tmp_path))
    count = pipeline.ingest(str(make_corpus(tmp_path)))
    assert count >= 2

    answer = pipeline.query("How are password resets handled?")
    assert answer.intent in ("question", "troubleshooting", "unknown")
    assert "SSO" in answer.text or "reset" in answer.text.lower()
    assert any("auth.md" in s for s in answer.sources)


def test_semantic_cache_hit_on_rephrased_query(tmp_path):
    pipeline = RAGPipeline(offline_config(tmp_path, cache_threshold=0.8))
    pipeline.ingest(str(make_corpus(tmp_path)))

    first = pipeline.query("How are password resets handled?")
    second = pipeline.query("How are password resets handled")
    assert not first.cached
    assert second.cached
    assert second.text == first.text


def test_no_relevant_documents_returns_honest_answer(tmp_path):
    pipeline = RAGPipeline(offline_config(tmp_path, min_score=0.9))
    pipeline.ingest(str(make_corpus(tmp_path)))
    answer = pipeline.query("quantum entanglement of pasta shapes")
    assert "could not find" in answer.text.lower()


def test_save_and_load_round_trip(tmp_path):
    pipeline = RAGPipeline(offline_config(tmp_path))
    pipeline.ingest(str(make_corpus(tmp_path)))
    pipeline.save()

    fresh = RAGPipeline(offline_config(tmp_path))
    fresh.load()
    assert fresh.store.count() == pipeline.store.count()
    answer = fresh.query("When are rollbacks triggered?")
    assert "rollback" in answer.text.lower() or "error rate" in answer.text.lower()


def test_timings_are_recorded(tmp_path):
    pipeline = RAGPipeline(offline_config(tmp_path))
    pipeline.ingest(str(make_corpus(tmp_path)))
    answer = pipeline.query("How are password resets handled?")
    assert "retrieve" in answer.timings.stages
    assert answer.timings.total_ms >= 0
