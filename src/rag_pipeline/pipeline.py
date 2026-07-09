"""The RAG pipeline: orchestrates ingest and query.

Query path:
    question -> intent check -> semantic cache check -> embed -> retrieve
             -> build grounded prompt -> generate -> cache -> answer

Each arrow is a seam: every stage is a separate object behind a small
interface, so any one of them can be swapped or tested in isolation.
"""

from dataclasses import dataclass, field

from rag_pipeline.cache import SemanticCache
from rag_pipeline.chunking import chunk_document
from rag_pipeline.config import Config
from rag_pipeline.documents import load_path
from rag_pipeline.embeddings import get_embedder
from rag_pipeline.intent import IntentClassifier
from rag_pipeline.llms import get_llm
from rag_pipeline.llms.base import build_prompt
from rag_pipeline.metrics import Timings
from rag_pipeline.vectorstores import get_vectorstore

NON_RETRIEVAL_INTENTS = {"greeting", "chitchat"}

# The canned-reply shortcut is fail-open: it fires only on a confident
# classification. A misrouted real question is far worse than a greeting
# that falls through to retrieval and gets an honest "nothing found".
INTENT_SHORTCUT_CONFIDENCE = 0.30

CANNED_RESPONSES = {
    "greeting": "Hello. Ask me anything about the indexed documents.",
    "chitchat": "I am focused on answering questions about the indexed documents. What would you like to know?",
}


@dataclass
class Answer:
    text: str
    sources: list = field(default_factory=list)
    intent: str = "question"
    cached: bool = False
    timings: Timings = field(default_factory=Timings)


class RAGPipeline:
    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.embedder = get_embedder(self.config)
        self.store = get_vectorstore(self.config)
        self.llm = get_llm(self.config)
        self.cache = SemanticCache(
            threshold=self.config.cache_threshold,
            max_entries=self.config.cache_max_entries,
        )
        self.intent_classifier: IntentClassifier | None = None

    # ------------------------------------------------------------------ ingest
    def ingest(self, path: str) -> int:
        """Load, chunk, embed, and index every supported file under path."""
        chunks = []
        for doc in load_path(path):
            chunks.extend(
                chunk_document(doc, self.config.chunk_size, self.config.chunk_overlap)
            )
        if not chunks:
            return 0
        vectors = self.embedder.embed_documents([c.text for c in chunks])
        self.store.add(vectors, chunks)
        # The classifier gets its OWN embedder instance. This matters for
        # stateful embedders like TF-IDF: fitting it on intent examples
        # must not overwrite the document-frequency table fitted on the
        # corpus, or retrieval quality silently degrades.
        self.intent_classifier = IntentClassifier(get_embedder(self.config))
        return len(chunks)

    # ------------------------------------------------------------------- query
    def query(self, question: str) -> Answer:
        timings = Timings()

        # 1. Intent routing: skip retrieval and generation for non-questions.
        intent = "question"
        if self.intent_classifier is not None:
            with timings.stage("intent"):
                result = self.intent_classifier.classify(question)
            intent = result.intent
            if intent in NON_RETRIEVAL_INTENTS and result.confidence >= INTENT_SHORTCUT_CONFIDENCE:
                return Answer(
                    text=CANNED_RESPONSES[intent], intent=intent, timings=timings
                )

        # 2. Embed the query once; reused by both the cache and the retriever.
        with timings.stage("embed"):
            query_vector = self.embedder.embed_query(question)

        # 3. Semantic cache: skip the LLM for repeated or rephrased questions.
        if self.config.cache_enabled:
            with timings.stage("cache_lookup"):
                cached = self.cache.get(query_vector)
            if cached is not None:
                return Answer(text=cached, intent=intent, cached=True, timings=timings)

        # 4. Retrieve, filtering out weak matches to keep the prompt clean.
        with timings.stage("retrieve"):
            results = [
                r
                for r in self.store.search(query_vector, top_k=self.config.top_k)
                if r.score >= self.config.min_score
            ]
        if not results:
            return Answer(
                text="I could not find anything relevant in the indexed documents.",
                intent=intent,
                timings=timings,
            )

        # 5. Generate a grounded answer.
        context_blocks = [(r.chunk.source, r.chunk.text) for r in results]
        prompt = build_prompt(question, context_blocks)
        with timings.stage("generate"):
            text = self.llm.generate(prompt)

        if self.config.cache_enabled:
            self.cache.put(query_vector, text)

        sources = sorted({r.chunk.source for r in results})
        return Answer(text=text, sources=sources, intent=intent, timings=timings)

    # ------------------------------------------------------------- persistence
    def save(self) -> None:
        self.store.save(self.config.index_path)
        if hasattr(self.embedder, "save"):
            self.embedder.save(self.config.index_path)

    def load(self) -> None:
        self.store.load(self.config.index_path)
        if hasattr(self.embedder, "load"):
            self.embedder.load(self.config.index_path)
        self.intent_classifier = IntentClassifier(get_embedder(self.config))
