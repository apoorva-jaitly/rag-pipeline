import numpy as np

from rag_pipeline.embeddings.tfidf import TfidfEmbedder


def test_vectors_are_normalized():
    emb = TfidfEmbedder()
    matrix = emb.embed_documents(["cats sit on mats", "dogs chase balls"])
    norms = np.linalg.norm(matrix, axis=1)
    assert np.allclose(norms, 1.0)


def test_similar_texts_score_higher_than_dissimilar():
    emb = TfidfEmbedder()
    docs = [
        "Kubernetes pods are scheduled onto worker nodes by the scheduler.",
        "The soup recipe requires onions, garlic, and fresh basil.",
    ]
    matrix = emb.embed_documents(docs)
    query = emb.embed_query("how does the kubernetes scheduler place pods on nodes")
    scores = matrix @ query
    assert scores[0] > scores[1]


def test_save_and_load_round_trip(tmp_path):
    emb = TfidfEmbedder()
    emb.embed_documents(["alpha beta", "gamma delta"])
    emb.save(tmp_path)

    fresh = TfidfEmbedder()
    fresh.load(tmp_path)
    assert fresh.num_docs == 2
    v1 = emb.embed_query("alpha")
    v2 = fresh.embed_query("alpha")
    assert np.allclose(v1, v2)
