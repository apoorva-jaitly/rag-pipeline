"""Embedding-based intent classification.

Routing queries by intent before retrieval lets a system send each query
down a cheaper or better-suited path: greetings never need retrieval,
troubleshooting queries can hit a runbook index, and out-of-scope queries
can be declined early. Skipping retrieval and generation for non-questions
is both a latency and a cost win.

Method: nearest centroid. Each intent is defined by a handful of example
phrases; the centroid of their embeddings represents the intent. A query is
assigned to the closest centroid, with a floor below which it is 'unknown'.
This is simple, fast, trainable from a dozen examples, and easy to explain,
which is exactly the profile you want for a first production classifier.
"""

from dataclasses import dataclass

import numpy as np

DEFAULT_INTENTS = {
    "greeting": [
        "hello",
        "hi",
        "hey",
        "hey there",
        "good morning",
        "hello there",
    ],
    "question": [
        "how do I configure the retry policy",
        "what is the maximum file size",
        "where can I find the audit logs",
        "why does the export fail",
        "how are requests routed between services",
        "how is data retention handled",
    ],
    "troubleshooting": [
        "the service is returning 500 errors",
        "login keeps failing with an SSO error",
        "the job is stuck and will not finish",
        "I am getting a timeout when uploading",
    ],
    "chitchat": [
        "tell me a joke",
        "what do you think about the weather",
        "who would win in a race",
    ],
}


@dataclass
class IntentResult:
    intent: str
    confidence: float


class IntentClassifier:
    """Nearest-centroid classifier over intent example embeddings."""

    def __init__(self, embedder, intents: dict | None = None, min_confidence: float = 0.15):
        self.embedder = embedder
        self.min_confidence = min_confidence
        self.labels = []
        self.centroids = None
        self.fit(intents or DEFAULT_INTENTS)

    def fit(self, intents: dict) -> None:
        all_examples = [ex for examples in intents.values() for ex in examples]
        if not all_examples:
            return
        # embed_documents fits vocabulary for the TF-IDF embedder
        matrix = self.embedder.embed_documents(all_examples)
        centroids = []
        cursor = 0
        self.labels = []
        for label, examples in intents.items():
            block = matrix[cursor : cursor + len(examples)]
            cursor += len(examples)
            centroid = block.mean(axis=0)
            norm = np.linalg.norm(centroid)
            centroids.append(centroid / norm if norm else centroid)
            self.labels.append(label)
        self.centroids = np.stack(centroids)

    def classify(self, query: str) -> IntentResult:
        if self.centroids is None:
            return IntentResult("unknown", 0.0)
        vector = self.embedder.embed_query(query)
        scores = self.centroids @ vector
        best = int(np.argmax(scores))
        confidence = float(scores[best])
        if confidence < self.min_confidence:
            return IntentResult("unknown", confidence)
        return IntentResult(self.labels[best], confidence)
