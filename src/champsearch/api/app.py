"""FastAPI entry point. Use one worker for the bounded in-process ingestion queue."""

import asyncio
import json
import re
import secrets
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated
from uuid import uuid4

import structlog
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field
from sse_starlette.sse import EventSourceResponse
from starlette.datastructures import UploadFile

from champsearch import __version__
from champsearch.ingestion.pdf import MAX_BYTES

from .compression import Compression
from .dashboard import router as dashboard
from .library import Previews, router
from .runtime import APISettings, Runtime, open_runtime

log = structlog.get_logger()
header = APIKeyHeader(name="X-API-Key", auto_error=False)


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    query: str = Field(min_length=1, max_length=4096)


def event(name: str, **data: object) -> dict[str, str]:
    return {"event": name, "data": json.dumps(data, ensure_ascii=False, allow_nan=False)}


async def stream(runtime: Runtime, lock: asyncio.Lock, query: str) -> AsyncIterator[dict[str, str]]:
    yield event("progress", stage="queued")
    try:
        async with lock:
            yield event("progress", stage="retrieving_and_verifying")
            answer, results = await runtime.agent.ask_with_evidence(query)
        if answer.status == "verified":
            paths = {r.chunk.chunk_id: r.path for r in results}
            for i, claim in enumerate(answer.claims, 1):
                yield event(
                    "citation", claim=i, source=asdict(claim.source), chunk_id=claim.chunk_id
                )
                yield event("nli", claim=i, entailment=claim.entailment)
                yield event("graph_path", claim=i, edges=[asdict(e) for e in paths[claim.chunk_id]])
            # Whitespace-preserving pieces, not live decoding of a potentially rejected draft.
            for token in re.findall(r"\S+\s*", answer.answer):
                yield event("token", text=token)
        else:
            yield event("abstained", message="Insufficient verified evidence.")
        yield event(
            "done", status=answer.status, attempts=answer.attempts, unavailable=answer.unavailable
        )
    except Exception as exc:
        await log.aerror("query_failed", error=type(exc).__name__)
        yield event("error", code="query_failed")


async def upload(request: Request, folder: Path) -> Path:
    content_type = request.headers.get("content-type", "").split(";")[0].lower()
    if content_type != "multipart/form-data":
        raise HTTPException(415, "Use multipart/form-data with a PDF field named file")
    length = request.headers.get("content-length", "")
    if not length.isdigit():
        raise HTTPException(411, "Content-Length required")
    if len(length) > 10 or int(length) > MAX_BYTES + 65536:
        raise HTTPException(413, "PDF too large")
    async with request.form(max_files=1, max_fields=0) as form:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise HTTPException(422, "Expected an uploaded file")
        name = re.sub(
            r"[^a-zA-Z0-9._ -]", "_", (file.filename or "").replace("\\", "/").split("/")[-1]
        )
        if not name.lower().endswith(".pdf") or await file.read(5) != b"%PDF-":
            raise HTTPException(415, "Expected a PDF")
        if file.size is None or file.size > MAX_BYTES:
            raise HTTPException(413, "PDF too large")
        await file.seek(0)
        path = folder / name[-160:]
        with path.open("xb") as target:
            while data := await file.read(1024 * 1024):
                await asyncio.to_thread(target.write, data)
        return path


def create_app() -> FastAPI:
    jobs: dict[str, dict[str, str]] = {}
    lock = asyncio.Lock()
    slots = asyncio.Semaphore(4)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        structlog.configure(
            logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
            processors=[
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.add_log_level,
                structlog.processors.JSONRenderer(),
            ],
        )
        cfg = APISettings()
        app.state.library = cfg.champsearch_library
        app.state.previews = Previews()
        app.state.key = cfg.champsearch_api_key.get_secret_value()
        async with open_runtime(cfg) as runtime:
            app.state.runtime = runtime
            yield

    app = FastAPI(title="ChampSearch", version=__version__, lifespan=lifespan)

    async def auth(key: Annotated[str | None, Depends(header)]) -> None:
        if not key or not secrets.compare_digest(key.encode(), app.state.key.encode()):
            raise HTTPException(401, "Invalid API key")

    app.add_middleware(Compression)
    app.include_router(dashboard)
    app.include_router(router, dependencies=[Depends(auth)])

    async def process(job: str, path: Path, temp: TemporaryDirectory[str]) -> None:
        try:
            async with lock:
                jobs[job]["status"] = "running"
                doc_id = await app.state.runtime.index(path)
                jobs[job].update(status="ready", doc_id=doc_id)
        except Exception as exc:
            jobs[job]["status"] = "failed"
            await log.aerror("ingest_failed", job_id=job, error=type(exc).__name__)
        finally:
            slots.release()
            await asyncio.to_thread(temp.cleanup)

    @app.get("/health")
    async def health() -> dict[str, str]:
        try:
            await app.state.runtime.health()
        except Exception as exc:
            raise HTTPException(503, "Storage unavailable") from exc
        return {"status": "ok", "version": __version__}

    @app.post(
        "/ingest",
        status_code=202,
        dependencies=[Depends(auth)],
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "required": ["file"],
                            "properties": {"file": {"type": "string", "format": "binary"}},
                        }
                    }
                },
            }
        },
    )
    async def submit(request: Request, background: BackgroundTasks) -> dict[str, str]:
        if slots.locked():
            raise HTTPException(429, "Ingestion queue full")
        await slots.acquire()
        temp: TemporaryDirectory[str] | None = None
        try:
            temp = TemporaryDirectory(prefix="champsearch-")
            path = await upload(request, Path(temp.name))
            if len(jobs) >= 128:
                oldest = next(k for k, v in jobs.items() if v["status"] in ("failed", "ready"))
                del jobs[oldest]
            job = uuid4().hex
            jobs[job] = {"job_id": job, "status": "queued"}
            background.add_task(process, job, path, temp)
            return jobs[job].copy()
        except BaseException:
            slots.release()
            if temp is not None:
                await asyncio.to_thread(temp.cleanup)
            raise

    @app.get("/ingest/{job_id}", dependencies=[Depends(auth)])
    async def status(job_id: str) -> dict[str, str]:
        if job_id not in jobs:
            raise HTTPException(404, "Unknown or expired job")
        return jobs[job_id]

    @app.post(
        "/query/stream",
        dependencies=[Depends(auth)],
        response_class=EventSourceResponse,
        responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
    )
    async def query(body: Question) -> EventSourceResponse:
        return EventSourceResponse(
            stream(app.state.runtime, lock, body.query),
            ping=15,
            send_timeout=30,
            headers={"Cache-Control": "no-store"},
        )

    return app


app = create_app()
