import numpy as np

from rag_pipeline.cache import SemanticCache


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def test_hit_on_identical_vector():
    cache = SemanticCache(threshold=0.95)
    vec = unit([1, 0, 0])
    cache.put(vec, "answer")
    assert cache.get(vec) == "answer"
    assert cache.stats.hits == 1


def test_miss_below_threshold():
    cache = SemanticCache(threshold=0.95)
    cache.put(unit([1, 0, 0]), "answer")
    assert cache.get(unit([0, 1, 0])) is None
    assert cache.stats.misses == 1


def test_near_duplicate_hits():
    cache = SemanticCache(threshold=0.95)
    cache.put(unit([1.0, 0.05, 0.0]), "answer")
    assert cache.get(unit([1.0, 0.0, 0.0])) == "answer"


def test_fifo_eviction():
    cache = SemanticCache(threshold=0.99, max_entries=2)
    cache.put(unit([1, 0, 0]), "a")
    cache.put(unit([0, 1, 0]), "b")
    cache.put(unit([0, 0, 1]), "c")  # evicts "a"
    assert cache.get(unit([1, 0, 0])) is None
    assert cache.get(unit([0, 0, 1])) == "c"
