# RAG Pipeline

A provider-agnostic Retrieval Augmented Generation (RAG) pipeline in pure Python. Swap embedders, vector stores, and LLMs with a single environment variable. Runs fully offline out of the box, with no API keys required.

```
question -> intent routing -> semantic cache -> embed -> retrieve -> grounded prompt -> LLM -> answer
```

## Why this exists

Most RAG examples are a thin wrapper around one vendor's SDK. This project takes the opposite approach: the pipeline is the product, and every provider sits behind a small interface.

| Component    | Offline default        | Pluggable alternatives                     |
|--------------|------------------------|--------------------------------------------|
| Embeddings   | Hashed TF-IDF (numpy)  | Sentence-Transformers, OpenAI              |
| Vector store | In-memory cosine       | Elasticsearch (dense_vector, script_score) |
| LLM          | Extractive answerer    | OpenAI, Anthropic, Ollama (local)          |

The parts that usually get skipped in RAG demos are part of the design here:

- **Semantic caching**: repeated or rephrased questions skip the LLM call entirely. Cache hits cost nothing and return in under a millisecond.
- **Intent routing**: greetings and chitchat never trigger retrieval or generation, saving both latency and tokens.
- **Stage-level latency instrumentation**: every answer reports how long embed, retrieve, and generate took, so a latency budget is actionable.
- **Grounded prompting with citations**: the LLM is constrained to the retrieved context and asked to cite sources, and every answer returns its source files.

## Quickstart (60 seconds, no API keys)

```bash
git clone <your-repo-url> && cd rag-pipeline
bash scripts/setup.sh          # venv + install + tests
source .venv/bin/activate

rag ingest data/sample_docs    # index the sample corpus
rag query "How do I rotate an API key?"
rag chat                       # interactive loop, type 'stats' for cache stats
```

Example output:

```
Most relevant passages (extractive mode, no LLM configured):

- To rotate an API key, create a new key, deploy it to all consumers, ...

Sources:
  - data/sample_docs/authentication.md

[intent=question] total=3.2ms (intent=0.4ms, embed=0.3ms, cache_lookup=0.1ms, retrieve=0.2ms, generate=2.2ms)
```

## Switching providers

Everything is selected through environment variables. No code changes.

```bash
# Local neural embeddings + local LLM (fully private, zero cost)
pip install -e ".[local]"
export RAG_EMBEDDER=sentence-transformers
export RAG_LLM=ollama                    # requires: ollama pull llama3.2

# Anthropic Claude for generation
pip install -e ".[anthropic]"
export RAG_LLM=anthropic
export ANTHROPIC_API_KEY=sk-ant-...

# OpenAI for both embeddings and generation
pip install -e ".[openai]"
export RAG_EMBEDDER=openai
export RAG_LLM=openai
export OPENAI_API_KEY=sk-...

# Elasticsearch as the vector store
pip install -e ".[elasticsearch]"
export RAG_VECTORSTORE=elasticsearch
export ES_URL=http://localhost:9200
```

See `.env.example` for the full list of settings, including chunk size, top-k, similarity floors, and cache thresholds.

## Using it as a library

```python
from rag_pipeline import RAGPipeline

pipeline = RAGPipeline()
pipeline.ingest("data/sample_docs")

answer = pipeline.query("When are rollbacks triggered?")
print(answer.text)
print(answer.sources)          # ['data/sample_docs/deployments.md']
print(answer.timings.summary())
```

## Project layout

```
src/rag_pipeline/
├── pipeline.py        # Orchestrator: the query path lives here
├── config.py          # All settings, from environment variables
├── documents.py       # Loading (.md, .txt, ...)
├── chunking.py        # Paragraph-aware chunking with overlap
├── cache.py           # Semantic query cache (cosine threshold)
├── intent.py          # Nearest-centroid intent classifier
├── metrics.py         # Per-stage latency timing
├── embeddings/        # tfidf | sentence-transformers | openai
├── vectorstores/      # memory | elasticsearch
└── llms/              # extractive | openai | anthropic | ollama
tests/                 # pytest suite, runs fully offline
scripts/               # setup.sh, ingest.sh, query.sh
docs/ARCHITECTURE.md   # Design decisions and trade-offs
```

## Design decisions

**Why abstract interfaces instead of a framework?** Each interface is two or three methods. That is small enough to read in a minute, big enough to swap OpenAI for Ollama without touching the pipeline, and it means the test suite runs offline against real implementations rather than mocks.

**Why a TF-IDF embedder at all?** It makes the repository runnable with zero setup, gives a deterministic baseline for testing retrieval logic separately from embedding quality, and demonstrates the mechanics (tokenization, term weighting, normalization) that neural embedders hide.

**Why brute-force cosine search?** Below roughly 100k chunks, one normalized matrix multiply is faster than the network hop to a vector database. Approximate nearest neighbor indexes earn their complexity only at scale. The interface makes upgrading a drop-in change.

**Why semantic caching?** Real user traffic is repetitive but rarely verbatim. Matching on embedding similarity instead of exact strings converts rephrasings into cache hits, which directly reduces LLM spend and collapses p50 latency for hot queries.

More detail in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Testing

```bash
pytest -v
```

The suite covers chunking edge cases, embedding normalization, cache hit and eviction behavior, intent classification, persistence round-trips, and the full ingest-to-answer path. Everything runs offline in a few seconds.

## Extending

- **New document type**: add a loader in `documents.py`.
- **New embedder / store / LLM**: implement the base class, register it in the package factory. Roughly 30 lines each; the Ollama provider uses only the standard library.
- **Hybrid retrieval**: the Elasticsearch adapter is the natural home for combining BM25 keyword scores with vector similarity.
- **Reranking**: add a cross-encoder pass between retrieve and generate in `pipeline.py`.

## License

MIT
