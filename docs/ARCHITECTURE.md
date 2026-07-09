# Architecture

## The query path

```
                 ┌────────────────────────────────────────────────┐
 question ──────>│ 1. Intent classifier (nearest centroid)        │
                 │    greeting/chitchat -> canned reply, stop     │
                 └───────────────────┬────────────────────────────┘
                                     │ question / troubleshooting
                 ┌───────────────────▼────────────────────────────┐
                 │ 2. Embed query (once, reused by cache + store) │
                 └───────────────────┬────────────────────────────┘
                 ┌───────────────────▼────────────────────────────┐
                 │ 3. Semantic cache (cosine >= threshold)        │
                 │    hit -> return cached answer, stop           │
                 └───────────────────┬────────────────────────────┘
                 ┌───────────────────▼────────────────────────────┐
                 │ 4. Vector store top-k search + score floor     │
                 └───────────────────┬────────────────────────────┘
                 ┌───────────────────▼────────────────────────────┐
                 │ 5. Grounded prompt -> LLM -> answer + sources  │
                 │    answer written back to the cache            │
                 └────────────────────────────────────────────────┘
```

Every numbered box is a separate module behind a small interface. That is the
entire architectural idea: the pipeline owns the flow, providers own the how.

## Component decisions

### Chunking (chunking.py)

Paragraph-first packing with sentence-level fallback and configurable overlap.

- Paragraphs are the natural semantic unit of prose; splitting mid-paragraph
  destroys meaning that the embedder then cannot recover.
- Overlap (default 120 chars) means a fact straddling a chunk boundary is
  fully contained in at least one chunk. The cost is a slightly larger index;
  the benefit is retrieval recall.
- Chunk size (default 800 chars) balances two failure modes: chunks too small
  lack the context to answer anything, chunks too large dilute the embedding
  and waste prompt tokens.

### Embeddings (embeddings/)

Two-method interface: `embed_documents`, `embed_query`. The split exists
because some models are asymmetric (query and passage prompts differ) and
because TF-IDF must fit document frequencies before it can embed queries.

All vectors are L2-normalized at the boundary, so dot product equals cosine
similarity everywhere downstream. Normalizing once at the source removes a
whole class of subtle scoring bugs.

The hashed TF-IDF default deserves a note: it uses the hashing trick into a
fixed 4096-dim space, unigrams plus bigrams, log-damped term frequency, and a
persisted document-frequency table. It is not competitive with neural
embeddings on semantic similarity, and it is not meant to be. It exists so
the pipeline runs and tests anywhere, instantly.

### Vector store (vectorstores/)

The in-memory store does brute-force cosine via one matrix multiply with
`argpartition` for top-k. At small scale this is simply the right call: it is
exact, has zero operational overhead, and is
faster than a network round trip until the corpus gets large.

The Elasticsearch adapter mirrors a common production pattern where one
cluster serves keyword search, log analytics, and vector search. It uses
`dense_vector` with `script_score` cosine similarity, and is the natural
place to add hybrid retrieval (BM25 + vector, e.g. reciprocal rank fusion).

Persistence for the in-memory store is deliberately boring: `.npz` for
vectors, JSON lines for chunks. Debuggable with `less`.

### Semantic cache (cache.py)

Exact-match caches fail on human traffic because people rephrase. The
semantic cache stores (query embedding, answer) pairs and returns the cached
answer when a new query's cosine similarity clears a high threshold
(default 0.95).

Trade-offs worth knowing:

- Threshold too low returns wrong answers for merely similar questions;
  too high and the cache never hits. 0.95 is a conservative starting point
  that should be tuned against real traffic.
- The cache must be invalidated when the index changes, or it will serve
  stale answers. In this implementation the cache is process-local and dies
  with the process; a shared cache (Redis) would need explicit invalidation
  on ingest.
- Eviction is FIFO for simplicity. LRU or TTL are easy upgrades.

### Intent classification (intent.py)

Nearest-centroid over embedded example phrases. Each intent is a handful of
examples; a query is assigned to the closest centroid, with an 'unknown'
floor. Why this over an LLM call or a trained classifier:

- It adds well under a millisecond, so it can sit in front of every query.
- It is trainable from a dozen examples and updatable without a deploy
  (intents are data, not code).
- Its failure mode is graceful: 'unknown' falls through to the normal
  retrieval path.

Routing greetings and chitchat away from the LLM is a real cost lever: in
support-style traffic a meaningful fraction of messages are not questions.

### LLM providers (llms/)

One method: `generate(prompt, system)`. The grounded prompt is built once in
`llms/base.py` and shared by all providers, so prompt engineering happens in
exactly one place. The prompt numbers each context block and labels it with
its source file, which enables citation and makes hallucination detectable
in review.

The extractive fallback (top overlapping sentences) is more useful than it
looks: it isolates retrieval quality from generation quality. If extractive
answers are good but LLM answers are bad, the problem is prompting or the
model. If extractive answers are bad, retrieval is broken and no model will
save it.

### Latency instrumentation (metrics.py)

Each stage is timed with a context manager and reported per answer. The
point is that a latency budget is only actionable when decomposed: 'p95 is
900ms' says nothing, 'generate is 850ms of it' says everything.

## Failure modes and honest limitations

- TF-IDF misses synonymy ('reboot' will not match 'restart' without shared
  tokens). Fix: switch `RAG_EMBEDDER` to a neural provider.
- No reranking stage; top-k order is raw embedding similarity. A
  cross-encoder reranker between retrieve and generate is the standard
  next step.
- Single-process, synchronous. A service wrapper (FastAPI) with async
  provider calls is the productionization path.
- The semantic cache can serve stale answers after re-ingest within one
  process lifetime; call sites should recreate the pipeline after ingest
  or clear the cache.
