# ChampSearch

**Multi-Modal Hybrid Search & Agentic Retrieval Engine with Claim Verification**

ChampSearch is an open-development research project by Abdur Rahman Ohi (`@ohi07`). It aims to improve retrieval from complex documents containing tables, charts and cross-document dependencies through layout-aware parsing, tri-modal retrieval, knowledge-graph traversal, and Natural Language Inference (NLI) entailment scoring.

> **Status: v0.1.0 — Phase 1 infrastructure scaffold.** The architecture below is a plan, not an implemented retrieval engine. NLI is probabilistic; its threshold is a decision rule, not a guarantee of factual accuracy. No benchmark results have been measured.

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
                                                 ├── Pass (≥ 0.75) ──► Verified SSE Response
                                                 └── Fail (< 0.75) ──► Query Rewrite (max 2 retries)
                                                                             │
                                                                             └── Retry or abstain
```

Generated claims are buffered until verified; SSE can deliver progress events before answer text. After exhausted retries, the system should explicitly abstain or label unsupported claims rather than stream them as verified. BGE-M3 will provide dense vectors; BM25 supplies a separate sparse lexical signal (BGE-M3 learned sparse weights are not BM25). Visual candidates and graph evidence must resolve to source pages before fusion.

## Target technology stack

- API and orchestration: Python 3.11+, FastAPI, SSE, LangGraph, Pydantic v2, OpenAI-compatible Ollama/vLLM client
- Document parsing and vision: Docling, PDF page rendering, ColPali/ColQwen2
- Storage and indexing: PostgreSQL parent-child metadata, Qdrant dense/sparse/visual indexes, Neo4j graph
- Reranking: `BAAI/bge-reranker-v2-m3`
- Claim verification: `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`
- Infrastructure and observability: Docker Compose, structured JSON logging, OpenTelemetry, Prometheus, Pytest

## Quickstart (Phase 1)

Prerequisites: Git, Python 3.11 or 3.12 (CI targets), Docker Engine/Desktop with Compose v2, and enough RAM/disk for three database containers. GPU/model downloads are not required for Phase 1.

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

PowerShell activation: `.\.venv\Scripts\Activate.ps1`. The optional `ml` extra declares the future heavier dependencies: install `pip install -e '.[dev,ml]'` only when preparing the model phases. Select the appropriate PyTorch CPU/CUDA build for your hardware. Dependencies have compatibility ranges rather than a resolved lockfile; model package integration and GPU compatibility will be checked when implemented.

## Benchmark ablations (planned)

| Pipeline Mode | Recall@5 | MRR | Citation Precision | Faithfulness |
| :--- | :---: | :---: | :---: | :---: |
| Naive Dense RAG | — | — | — | — |
| Hybrid (Dense + BM25) + Reranker | — | — | — | — |
| **ChampSearch (Full Tri-Modal + NLI)** | — | — | — | — |

## Development roadmap

| Phase | Scope | Status |
|---|---|---|
| 1 | Package skeleton, dependency declaration, Compose, checks | Scaffold |
| 2 | Docling ingestion, metadata and tri-modal indexing | Planned |
| 3 | Parallel retrieval, weighted RRF, cross-encoder | Planned |
| 4 | LangGraph agent, claim verification, bounded retries | Planned |
| 5 | FastAPI SSE, API container, evaluation harness | Planned |

No API server, model code, database schemas, JSON logging setup, or benchmark runner exists yet. Each later module will use type hints, async I/O where appropriate, structured logging and isolated tests with mocked external services.
