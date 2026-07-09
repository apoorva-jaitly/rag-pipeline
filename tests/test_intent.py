from rag_pipeline.embeddings.tfidf import TfidfEmbedder
from rag_pipeline.intent import IntentClassifier


def make_classifier():
    return IntentClassifier(TfidfEmbedder(), min_confidence=0.05)


def test_greeting_detected():
    clf = make_classifier()
    assert clf.classify("hello there, good morning").intent == "greeting"


def test_troubleshooting_detected():
    clf = make_classifier()
    result = clf.classify("login keeps failing with an SSO timeout error")
    assert result.intent == "troubleshooting"


def test_unrelated_text_is_unknown():
    clf = make_classifier()
    result = clf.classify("zzzz qqqq xxxx")
    assert result.intent == "unknown"
