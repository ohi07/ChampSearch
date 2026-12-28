# ChampSearch performance and UX audit

Scope: repository at `e8de656` (v0.5.0), compared with this branch. No production
traffic, query traces, or field Web Vitals were available. The read priorities below
are based on fan-out, repeatability and a local SQL measurement, not a production
latency ranking. This is not an answer-quality or model-speed benchmark.

## Findings before editing

Paths in this section are relative to `src/champsearch/`.

| Subsystem | Verified from baseline | Required runtime checks |
|---|---|---|
| Storage | **N+1** in `ingestion/store.py:Store.pages`: streamed one parent query, then selected children by parent ID inside the loop. Loading pages with a flat join would duplicate PNGs. | Count SQL statements, preserve order and image-only pages; test failure, retries and concurrent ingestion on PostgreSQL. |
| Graph | **Per-chunk write fan-out** in `indexing/graph.py:GraphIndex.write`: separate transaction and two Cypher calls (delete then merge) for each child. Not an ORM lazy-load. | Check transaction arguments in tests and replay a partial retry against live Neo4j. |
| Retrieval | `retrieval/pipeline.py:_resolve` already hydrates IDs with one ready-only SQL join, no PNGs. `retrieval/sources.py` makes one graph query, and `evaluation.py` checks the corpus in a set query. No additional SQL N+1 found. | Measure real candidate distribution, cold/warm latency and memory with realistic PDF sizes. |
| Cache | `agents/graph.py` can repeat retrieval for subquestions and rewrites. `api/runtime.py` passed every search directly through embedding, dense/BM25, visual and graph sources, hydration and reranking. Health/job reads require freshness. | Test Redis hit, outage, tampering, settings isolation and invalidation. Confirm actual hit rate before enabling. |
| API and media | `api/app.py` had health, upload, single-job lookup and an SSE stream. **No unpaginated collection endpoint**; SSE events are not list pages. No response compression configured. `ingestion/pdf.py` stores RGB PNGs for visual indexing, not public thumbnails. | Exercise auth, cursor boundaries, image sizes, content negotiation and uncompressed SSE. |
| UI | No first-party pages, inputs, image gallery, likes, design tokens or loading/empty/error states. No existing app CLS source to measure. FastAPI's generated docs are not the product UI. New risks: navigation wrapping, dynamic filenames, delayed thumbnails, status feedback, changing results and font substitution. | Test the new shell in a browser with long names, slow responses, empty data, failures, phone widths, and reduced motion. |

## Changes, by request

| # | Change and implementation |
|---|---|
| 1 | **Redis** — `api/cache.py`, `api/runtime.py`, `ingestion/store.py`: cache only complete, nonempty API retrieval results. Planning, answer generation and NLI still run. CLI search, ablations, job state and health are not cached. See operations below. |
| 2 | **Search** — `web/app.js`: wait 300 ms after the last filename edit, abort on each subsequent edit, page change or navigation, ignore stale completions. Model queries are explicit submissions only. Stop, resubmit or navigate to abort the old stream. Client cancellation cannot guarantee immediate release of a running model thread. |
| 3 | **Lazy loading** — `web/app.js`, `web/style.css`: IntersectionObserver defers authenticated preview requests. Explicit dimensions, native lazy loading, fixed preview slots and object-fit prevent image reflow. Abort requests and revoke blob URLs when replaced. |
| 4 | **WebP** — `api/library.py`: generate a selected 320/720/1440 px maximum-width derivative off the event loop, without upscaling. Select by rendered width × device pixel ratio when first visible. Limit to two conversions at once and a 16 MiB process LRU. Original PDF and model PNG remain unchanged. No pre-existing static raster assets; decorative landscape and icons are drawn locally in `web/art.js`. |
| 5 | **Pagination** — `api/library.py`: the only collection, GET `/documents`, filters literal, case-insensitive filename substrings and ready rows; stable document SHA order, exclusive `after`, default 12, hard maximum 48 (422 outside 1–48). Limit + 1 before grouped page counts in one SQL statement. Pass `next_cursor` unchanged until null; reset for new filters. New documents sorting before a cursor appear on refresh. Substring matches may still scan many filenames; profile before adding a trigram index. |
| 6 | **N+1** — load ordered children once for a bounded 100-page PDF, then stream one PNG-bearing page at a time. Trade-off: one document's child text in memory. Neo4j now runs two parameterized UNWIND queries in one transaction per nonempty page. Retried chunks with zero facts still clear prior evidence. Per-passage model extraction is intentional, not an ORM query. |
| 7 | **Compression** — `api/compression.py`: negotiate Brotli or gzip via Accept-Encoding quality values and Vary. Compress complete HTML/CSS/JS/JSON responses ≥512 bytes only when smaller. Skip SSE, streaming, ranges, already compressed, no-transform, error and image responses. |
| 8 | **Skeletons** — `web/app.js`, `web/style.css`: card frames and text lines during list loads, answer lines during retrieval and verification. |
| 9 | **Optimistic UI** — immediate pending filename in a reserved Library slot, plus upload/indexing status elsewhere. Clear on failure and restore controls with a retry message. Only display indexed data after job confirmation. Unknown status is not treated as success. No likes API existed; none invented. |
| 10 | **Layout stability** — reserved image, pending status, header and dialog regions, text truncation/wrapping, system fonts and a non-layout landscape canvas. No ads or external embeds. |
| 11 | **Responsive layout** — `web/index.html`, `web/style.css`: fluid grid and type, second navigation row ≤890 px, compact controls, stacked filter and wrapped suggestions ≤575 px. Matrix below. |
| 12 | **Empty states** — disconnected, disabled, empty, filtered and failed Library views each offer one next action. History is limited to the last 30 verified questions in tab memory; empty History leads to Ask. Insufficient evidence is distinguished from transport failure. |
| 13 | **Transitions** — short opacity/position and control transitions, disabled along with skeleton animation by prefers-reduced-motion. |

## Deployment and rollback

- Reinstall the project or rebuild the API image. `pyproject.toml` includes Redis,
  Brotli and Pillow (with WebP support), and packages the dashboard assets. No npm,
  CDN, remote fonts, image conversion worker, additional model or file migration.
  Existing one-worker and trusted-PDF requirements still apply.
- Open `/` on loopback or HTTPS. The static dashboard is public but contains no
  data or credentials. `GET /session` validates the same X-API-Key as the other
  protected endpoints. Set `CHAMPSEARCH_LIBRARY=true` **only** if every key holder
  is allowed to browse every ready filename and rendered page. Default false;
  listing and previews return 403 with a valid key when disabled. Use private
  access logs or redact query strings because filename filters use GET. Do not
  cache API data in a shared proxy; preserve Vary and forward Accept-Encoding.
  Do not recompress encoded responses. Disable buffering/compression on
  `/query/stream` at any reverse proxy. Serve under the origin root.
- Redis is **off by default**. For the private Compose service set
  `DOCKER_REDIS_URL=redis://redis:6379/0` in `.env`, then run
  `docker compose --profile api --profile cache up -d --build --wait`.
  No Redis host port or disk persistence; 128 MiB, allkeys-lru. Only use this
  unauthenticated service on a trusted backend network. For a host API set
  `REDIS_URL` to a private server instead; use authenticated TLS for remote Redis.
  Cached evidence contains document text and metadata; signatures are not encryption.
- Keys: `champsearch:v1:<configuration-and-key-namespace>:<corpus-revision>:search:<query-HMAC>`.
  Signed JSON, 120 s TTL. A ready transition rotates a singleton revision inside
  the PostgreSQL transaction for API and CLI ingestion. A racing stale fill
  remains in the old namespace until expiry. Pending, duplicate and rolled-back
  work does not rotate. The cache adds one indexed revision lookup on each
  enabled search. Invalid entries become misses; Redis errors/timeouts (150 ms
  operation budget) log a warning and fall back to live retrieval. A failing
  primary store is not bypassed. Invalid Redis URL configuration must be fixed.
- Startup creates and seeds the additive `corpus_revision` table using existing
  schema initialization. Ensure DDL privileges or provision it before rollout.
  Upgrade **all** writers together. Never mix old CLI writers with caching.
  There is no delete/update API: future mutations must rotate the revision and
  evict affected previews. After manual DB/index changes or restores, restart
  workers and invalidate the private cache namespace before serving results.
- To disable, unset Redis URLs, set browsing false and restart the API. Stop the
  optional cache service separately. To revert code, roll back the review commits
  in reverse order; the extra table can remain unused. No destructive down migration.

## Verification

Local PostgreSQL: one synthetic document, 100 pages, two chunks per page, tiny
placeholder images. One warm-up then ten reads of `Store.pages` with fresh
sessions. Median **34.75 ms → 4.88 ms**, **101 → 2** SQL statements. This
isolates database access, not PDF conversion, actual image transfer or total
ingestion latency. The graph test captured one two-statement transaction for
two chunks with a mocked driver; no real graph latency claim.

Python 3.12: 74 tests passed with disposable PostgreSQL and Redis, including
concurrency, cache invalidation, auth, filtering, page bounds, image dimensions,
compression and SSE. Ruff lint and formatting, strict mypy, JS syntax, dependency
check, YAML parsing and a wheel build with the four dashboard assets passed.
Reproduce the Python checks in a dev environment:

```sh
python -m pip install -e '.[dev]'
ruff check .
ruff format --check .
mypy
# Supply CHAMP_TEST_DB (postgresql+asyncpg) and CHAMP_TEST_REDIS (redis)
# pointing ONLY at disposable services to include both integration tests.
pytest -q
node --check src/champsearch/web/app.js
node --check src/champsearch/web/art.js
uv build --wheel
```

### Responsive matrix

Headless Chromium 158 against a local Uvicorn instance with real auth, SQL
listing, preview generation and SSE framing. SQLite fixtures: 15 two-page
documents including a 139-character filename. Model inference and indexing
were simulated. Tested dimensions in CSS pixels: **320×640, 375×812,
768×1024, 1024×768, 1440×900, 1920×1080**.

| Page / state | Widths tested | Issue or risk addressed | Observed |
|---|---|---|---|
| Ask, connecting, verified answer | 320, 375, 768, 1024, 1440, 1920 | Header crowding, wrapping prompts, long citation identifiers | Compact controls and numbered references; no horizontal overflow |
| Library, filtered empty, page 2 | 320, 375, 768, 1024, 1440, 1920 | Long filenames, eager preview work, sparse last page | Stable grid, ellipsis, working Next/Previous; initial previews fetched: 2, 2, 6, 6, 12, 12 of 12 respectively |
| Page reader | 320, 375, 768, 1024, 1440, 1920 | Wide title, tall page, navigation clipping | Bounded dialog, second page loaded; controls fit |
| History, populated and cleared | 320, 375, 768, 1024, 1440, 1920 | Empty view, flexible row size | Question present, clear returned to Ask action; no overflow |

At each width a five-letter filename burst (30 ms between letters) sent one
list request. Chromium's layout-shift observer recorded zero non-input shift
through the first populated Library render in each run, not a field CLS guarantee.
Additional desktop scenarios: delayed stale result ignored, motion disabled,
failed background indexing removed the provisional row and re-enabled upload,
successful indexing cleared the row and refreshed results, Stop prevented a
late answer, and disconnect cleared history. No browser script errors.

### Still needs deployment QA

- Run Compose configuration validation and start the actual images. No Docker
  daemon was available here. Test a trusted PDF with live Docling, Qdrant,
  Neo4j, LLM, reranker and NLI. Check graph replacement on retry, warm/cold
  retrieval p50/p95, memory, cache hit ratio and outage latency.
- Check Safari/Firefox and physical touch devices, keyboard/screen reader,
  zoom, high-DPI preview quality and slow mobile networks. Verify first SSE
  progress delivery through the production proxy, access-log redaction and
  effective TLS/private-cache configuration. Confirm with the operator before
  enabling browsing. Generated Swagger/ReDoc interfaces were not redesigned
  or included in the first-party dashboard matrix.
