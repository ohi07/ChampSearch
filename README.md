# ChampSearch

**Multi-Modal Hybrid Search & Agentic Retrieval Engine with Claim Verification**

ChampSearch is an Apache-2.0 open-source research project by Abdur Rahman Ohi (`@ohi07`). It aims to improve retrieval from complex documents containing tables, charts and cross-document dependencies through layout-aware parsing, tri-modal retrieval, knowledge-graph traversal, and Natural Language Inference (NLI) entailment scoring.

> **v0.5.0 — Phase 5.** Use the CLI or [local FastAPI service](docker/README.md) to ingest PDFs and ask cited questions. A [three-way evaluation runner](evals/README.md) is included. NLI is probabilistic; its threshold is a decision rule, not a guarantee of factual accuracy. No benchmark results have been measured.

## Target architecture

```text
User Query
   │
   ▼
[LangGraph Query Router & Decomposer]
   │
   ├──► Qdrant (Dense BGE-M3 + Sparse BM25) ──┐
   ├──► ColPali (Visual Page Patch Index) ────┼──► [Reciprocal Rank Fusion (RRF)]
   └──► Neo4j (2-Hop Entity Knowledge Graph) ─┘               │
                                                              ▼
                                                [Cross-Encoder Reranker]
                                                              │
                                                              ▼
                                              [Grounded Generator w/ Citations]
                                                              │
                                                              ▼
                                               [DeBERTa-v3 NLI Verifier]
                                                 ├── Pass (≥ 0.75) ──► Verified answer via SSE
                                                 └── Fail (< 0.75) ──► Query Rewrite (max 2 retries)
                                                                             │
                                                                             └── Retry or abstain
```

The agent withholds the full answer until every claim passes. It abstains after exhausting retries. BGE-M3 provides dense vectors; BM25 supplies a separate sparse lexical signal (BGE-M3 learned sparse weights are not BM25). Visual candidates and graph evidence must resolve to source pages before fusion.

## Target technology stack

- API and orchestration: Python 3.11+, FastAPI, SSE, LangGraph, Pydantic v2, OpenAI-compatible Ollama/vLLM client
- Document parsing and vision: Docling, PDF page rendering, ColPali/ColQwen2
- Storage and indexing: PostgreSQL parent-child metadata, Qdrant dense/sparse/visual indexes, Neo4j graph
- Reranking: `BAAI/bge-reranker-v2-m3`
- Claim verification: `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`
- Infrastructure and observability: Docker Compose, structured JSON logging, OpenTelemetry, Prometheus, Pytest

## Start the databases

Prerequisites: Git, Python 3.11 or 3.12 (CI targets), Docker Engine/Desktop with Compose v2.24+, and enough RAM/disk for three database containers. Starting the databases and running the default tests do not require GPU/model downloads.

```bash
git clone https://github.com/ohi07/ChampSearch.git
cd ChampSearch
cp .env.example .env
# Edit .env and replace the three sample secrets with unique strong values.
docker compose config --quiet
docker compose up -d --wait
docker compose ps
```

Windows PowerShell: replace `cp .env.example .env` with `Copy-Item .env.example .env`.

| Dependency | Local address | Persistence |
|---|---|---|
| PostgreSQL | `localhost:5432` | `postgres_data` |
| Qdrant | `http://localhost:6333` (gRPC 6334) | `qdrant_data` |
| Neo4j | `http://localhost:7474` (Bolt 7687) | `neo4j_data` |

Each service has a readiness healthcheck; the host ports are customizable and bound to loopback. Changing published ports requires updating the corresponding application URI in `.env` too. `NEO4J_USER` must be `neo4j` for initial Community Docker authentication. Initial database passwords are applied to new volumes, not automatically rotated on existing volumes.

Stop services with `docker compose down` (keeps data). Avoid `docker compose down -v` unless you intend to delete the database volumes and their contents. Do not expose these ports publicly; for production, use private networks, managed secrets, TLS, backups, patch/digest updates and operational monitoring. The pinned image tags are starting points, not a security audit.

### Python development and checks

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
ruff check .
ruff format --check .
mypy
pytest
```

PowerShell activation: `.\.venv\Scripts\Activate.ps1`.

## Index one PDF

With the virtual environment active, the database stack healthy and a local Ollama server
running, start with a small, trusted PDF. The first run downloads substantial model weights.
Choose a PyTorch build appropriate to the host. CPU mode is available but can be slow.
If upgrading from Phase 1, set `VISUAL_MODEL=vidore/colpali-v1.3-merged` in your existing
`.env` for the standalone model rather than the adapter.

```bash
python -m pip install -e ".[dev,ml]"
ollama pull qwen2.5:7b
champsearch-ingest "data/sample.pdf"
```

Supply your own PDF at that path. Alternatively, set `LLM_BASE_URL`, `LLM_API_KEY` and
`LLM_MODEL` to a trusted OpenAI-compatible endpoint with JSON object support. **Document
chunks are sent to that endpoint** for relationship extraction. The default is local.
Do not commit private PDFs or credentials.

| Stage | Output |
|---|---|
| Docling | Per-page Markdown, structured table data and rendered PNGs; 50 MiB / 100 pages maximum |
| PostgreSQL | SHA-256 document → one-based page parents → child chunks up to 1,600 characters |
| Qdrant text | BGE-M3 dense vectors (1,024 dimensions) and FastEmbed BM25 with collection IDF |
| Qdrant visual | ColPali page multivectors (128 dimensions per vector), MaxSim, no HNSW |
| Neo4j | Case-folded Entity keys and directed FACT edges with predicate, document, page and chunk IDs |

Tables remain intact in page metadata even when their Markdown spans chunks. Image-only
pages still receive visual vectors. Entities must occur in the chunk; predicates are
model-generated, not verified facts. Only retrieved text chunks can support answer claims.

### Verify and retry

Look for a JSON `document_ready` event. Run the same command again: `already_indexed`
means identical PDF bytes were parsed but the index writes were skipped. To inspect status:

```bash
docker compose exec postgres psql -U champsearch -d champsearch -c "SELECT id, status FROM documents;"
```

Substitute your configured database and user if changed. Schema creation is automatic on
first run. Initialize once before running multiple workers. PostgreSQL serializes writes
for each document using a row lock held during indexing. External stores do not share a
transaction: on failure, partial vectors or graph edges may exist and the document stays
`pending`. Fix the failed dependency and rerun the same PDF. Stable IDs overwrite partial
points and each graph write replaces that chunk's facts. Search includes only documents marked
`ready`. A completed document is not automatically reindexed after changing model settings.
Use a fresh, separate database and collections for incompatible models.

## Search indexed PDFs

After indexing at least one PDF, use the same database settings, collections and embedding
models. If upgrading from v0.2.0, reinstall the editable package for the new CLI. There
is no schema change and no reindex is needed for compatible Phase 2 indexes.

```bash
python -m pip install -e ".[dev,ml]"
champsearch-search "Which region had the largest revenue increase?"
```

Search returns **evidence, not a generated answer**. JSON on stdout contains:

- `results`: up to five text chunks. Each includes source filename, document ID, one-based
  page, page ID, chunk ID, per-source ranks, fusion and reranking scores, and any graph
  evidence path. Scores measure ranking, not truth or calibrated confidence.
- `image_only`: separate page references (up to the context limit) for visual matches
  with no text chunk. The text reranker cannot interpret their images.
- `unavailable`: enabled branches that failed or timed out. If all fail, the command exits
  nonzero. Database or reranker failures also fail the search. Logs go to stderr.

The first query can download model weights. No generative LLM is called during search.
The CLI reloads models on each invocation; reuse a Retriever in long-lived Python code.
A timeout cancels the branch wait, not a running native model call in a worker thread.

### How ranking works

1. Run BGE-M3 dense, BM25 sparse, ColPali MaxSim and Neo4j searches concurrently.
   Neo4j matches case-folded query phrases of one to five tokens (first 64 tokens,
   at most 12 matched seeds) and follows FACT edges one or two hops in either direction.
   Exact phrase matching can miss aliases. Paths retain the original fact direction.
2. Resolve hit IDs against PostgreSQL. Discard unknown and pending chunks, including
   paths with missing or pending intermediate evidence. Give each visual page one
   vote for its highest-ranked child; without a text or graph match, use word overlap
   with the query and then document order.
3. Sum `weight / (RRF_K + rank)` over enabled lists, starting at rank 1 and ignoring
   duplicate votes within a list. Break ties by chunk ID. Rerank up to 25 chunks with
   `BAAI/bge-reranker-v2-m3` (512-token pair limit), preserving fusion order on ties.
   Long passages can be truncated for scoring; the returned source text is unchanged.

Set `RRF_DENSE_WEIGHT`, `RRF_BM25_WEIGHT`, `RRF_VISUAL_WEIGHT` and `RRF_GRAPH_WEIGHT`
in `.env` (default 1 each; zero disables a branch). Keep at least one branch enabled.
Defaults: `RRF_K=60`, `RETRIEVAL_TOP_K=25` (max 100), `CONTEXT_TOP_K=5` (no higher
than the candidate count), `RETRIEVAL_TIMEOUT=120` seconds per source. Raise the timeout
for slow first-run downloads. All settings in the Phase 2 template remain valid.

## Ask a question with citations

Use the same indexed documents, database credentials and JSON-capable LLM as ingestion.
After upgrading, reinstall the editable package so the new command is available.
Existing compatible Phase 2/3 indexes do not need rebuilding.

```bash
python -m pip install -e ".[dev,ml]"
champsearch-ask "Which region had the largest revenue increase?"
```

The CLI prints one JSON object to stdout. Logs go to stderr. A successful result has
`status: verified`, a plain-text `answer` with `[doc_id:page]` citations, and `claims`
with sentence text, filename, page, document ID, exact chunk ID and entailment score.
`attempts` counts retrieval rounds, and `unavailable` lists any degraded search branches.
An `abstained` result contains no rejected claims. Transport, model execution or invalid
score errors exit nonzero rather than returning an unverified answer.

**Data handling:** The configured LLM receives the question, search terms and selected
passages. Keep the endpoint local for private documents. The NLI model runs locally and
downloads weights on first use. Reusing the search models, NLI model and a local LLM on
the same GPU requires enough combined memory. Set `MODEL_DEVICE=cpu` to offload the
Python models; Ollama or vLLM device selection is separate.

### Verification policy

1. LangGraph asks for one to three search queries. A malformed plan falls back to the
   original question. Subqueries run serially, each using the parallel Phase 3 retriever.
   Merge by alternating ranks and deduplicating chunks up to `CONTEXT_TOP_K` (default 5).
2. The generator answers the original question with up to ten short English sentences.
   Each must point to exactly one numbered excerpt. The program renders the citation
   from stored metadata, never from a model-supplied document ID. This distinguishes
   chunks on the same page. Image-only references are not text evidence.
3. The DeBERTa classifier scores each selected chunk as premise and sentence as hypothesis.
   Every score must reach `NLI_THRESHOLD` (default 0.75). Overlong pairs fail rather than
   being silently truncated. This conservative format may reject valid abbreviations,
   long passages, or facts requiring multiple excerpts. Passing NLI does not prove truth,
   completeness, or that the source document itself is reliable.
4. Missing evidence, malformed answers, invalid source pointers or low scores discard
   the entire draft. Rewrite and retrieve fresh evidence up to `MAX_QUERY_RETRIES`
   (0–2, default 2). After three total attempts at most, return an abstention.

## FastAPI and verified streaming

For Docker setup and host-side alternatives, see [deployment instructions](docker/README.md).
Set a private `CHAMPSEARCH_API_KEY` of at least 32 printable ASCII characters in `.env`.
The API is opt-in: `docker compose --profile api up -d --build --wait`. On Windows with
the Python environment and databases running, you can instead start
`uvicorn champsearch.api.app:app --host 127.0.0.1 --port 8000 --workers 1`.

Open [the dashboard](http://127.0.0.1:8000/) and select **Connect**. The key and
question history stay in the tab, not local storage. The static shell is public.
Browsing is off by default: set `CHAMPSEARCH_LIBRARY=true` only if every API key
holder may view all indexed filenames and rendered pages. Restart the API after
changing configuration. [Audit, Redis setup, and QA matrix](docs/performance-and-ux.md).

| Endpoint | Behavior |
|---|---|
| GET `/health` | Public storage check; 503 if a database is unavailable |
| GET `/session` | Validate the key and check browsing availability |
| GET `/documents` | Ready files by name (`q`), `limit` 1–48, `after` cursor; requires browsing |
| GET `/documents/{doc_id}/pages/{page}/preview` | WebP, `size=small\|medium\|large`; requires browsing |
| POST `/ingest` | Multipart `file` field, PDF up to 50 MiB, returns HTTP 202 and a job ID |
| GET `/ingest/{job_id}` | Returns queued, running, ready (with document ID), or failed |
| POST `/query/stream` | JSON body with a `query` string; returns server-sent events |

Use the same key in the `X-API-Key` header for the listed endpoints except health. Open
[interactive docs](http://127.0.0.1:8000/docs) for upload and status. For streaming
in PowerShell, set the key for the current shell and run:

```powershell
$key = Read-Host "ChampSearch API key" -MaskInput
curl.exe -N -H "X-API-Key: $key" -H "Content-Type: application/json" --data-raw '{"query":"Which region grew fastest?"}' http://127.0.0.1:8000/query/stream
```

The stream sends `progress` while working. Only a fully verified draft produces
`citation`, `nli`, `graph_path` and `token` events. Concatenate each token's `text`
without adding spaces. These are buffered text pieces, not raw model decoding.
An `abstained` event replaces unsupported answers. A successful stream ends in
`done`; treat `error` or a missing `done` as an incomplete request. Graph edges
are retrieval metadata, not additional verified claims.

### Test scope

`pytest` uses SQLite, in-memory Qdrant and test doubles for models and Neo4j. Set
`CHAMP_TEST_DB` to a **disposable** `postgresql+asyncpg://...` database and run `pytest`
to exercise PostgreSQL persistence and concurrent ingestion. Tests create tables and
leave generated test rows there. The agent integration test uses LangGraph, the OpenAI SDK
with a simulated HTTP transport, and a fake entailment scorer to exercise rejection,
rewriting and a successful citation. Tests do not validate real neural weights, the Docker
stack or live Neo4j. Dependency ranges are not a deployment lockfile.

## Benchmark ablations

[Run the benchmark](evals/README.md) to compare dense-only, hybrid + reranker and
full ChampSearch on a golden JSONL dataset. The Markdown report includes Recall@5,
MRR@5, citation precision, NLI-based faithfulness and coverage. No model performance
numbers are published until a live run is available.

## Development roadmap

| Phase | Scope | Status |
|---|---|---|
| 1 | Package skeleton, dependency declaration, Compose, checks | Implemented |
| 2 | Docling ingestion, metadata and tri-modal indexing | Implemented |
| 3 | Parallel retrieval, weighted RRF, cross-encoder | Implemented |
| 4 | LangGraph agent, claim verification, bounded retries | Implemented |
| 5 | FastAPI SSE, API container, evaluation harness | Implemented |

## License

Copyright 2026 Abdur Rahman Ohi. ChampSearch code is distributed under the
[Apache License 2.0](LICENSE). Third-party software, models and datasets retain their own terms.
