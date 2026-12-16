# Local API deployment

Use Docker Compose v2.24+ and run commands from the repository root. The database
stack runs without the optional `api` profile. The API image includes large ML packages;
weights download on first use. The default Compose service does not request a GPU.

1. Copy `.env.example` to `.env` if needed. Replace the three database secrets and set
   `CHAMPSEARCH_API_KEY` to a new secret, e.g. the output of:
   `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
2. Start a trusted OpenAI-compatible JSON-capable model server. For the default Ollama
   setup pull `qwen2.5:7b`. Set `DOCKER_LLM_BASE_URL` to an address reachable **from
   the container**. The default uses `host.docker.internal`; a host service listening
   only on loopback may not be reachable from Docker. In that case run the API on the
   host instead of exposing your LLM to the public network.
3. Start and inspect services:

```bash
docker compose --profile api config --quiet
docker compose --profile api up -d --build --wait
docker compose --profile api ps
docker compose logs -f champsearch-api
```

Open http://127.0.0.1:8000/docs and use **Authorize** to enter the key. For a host-side
API with the Python environment activated, run only the dependency services
(`docker compose up -d --wait`), then run
`uvicorn champsearch.api.app:app --host 127.0.0.1 --port 8000 --workers 1`. Host-side
inference uses `LLM_BASE_URL`, not `DOCKER_LLM_BASE_URL`.

## Scope and recovery

- Use a dedicated project-specific `.env`. The service reads it at runtime. The image
  excludes it and all user documents. The external LLM receives question and excerpt
  text. Treat graph paths as model-derived metadata, not verified statements.
- The API requires one process. Four ingestion slots share a single model lock with
  queries. The latest 128 job records are in memory, not a durable queue. A restart
  loses job status and unfinished uploads. Resubmit the same PDF to recover. Indexed
  data persists in the database volumes. Use only trusted PDFs.
- `/health` checks the three stores. It does not run a model, probe Ollama, or guarantee
  that the GPU has enough memory. A first query can take longer than subsequent ones.
- This is a local single-user setup. Do not expose the service publicly without TLS,
  per-user access controls, request limits, isolated PDF workers and durable job handling.
- Stop with `docker compose --profile api down`. Adding `-v` destroys the volumes.
