import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from champsearch.agents.graph import Answer
from champsearch.api import app as api
from champsearch.retrieval.pipeline import Chunk, PageRef, Result
from champsearch.retrieval.sources import Edge
from champsearch.verification.nli_verifier import VerifiedClaim

KEY = "a" * 40
AUTH = {"X-API-Key": KEY}


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, AsyncMock]]:
    runtime = AsyncMock()

    @asynccontextmanager
    async def fake(cfg: api.APISettings) -> AsyncIterator[AsyncMock]:
        yield runtime

    monkeypatch.setattr(api, "open_runtime", fake)
    for name in ["POSTGRES_PASSWORD", "QDRANT_API_KEY", "NEO4J_PASSWORD", "CHAMPSEARCH_API_KEY"]:
        monkeypatch.setenv(name, KEY)
    with TestClient(api.create_app()) as http:
        yield http, runtime


def test_health_and_auth(service: tuple[TestClient, AsyncMock]) -> None:
    client, rt = service
    assert client.get("/health").status_code == 200
    rt.health.side_effect = RuntimeError("secret")
    unavailable = client.get("/health")
    assert unavailable.status_code == 503 and "secret" not in unavailable.text
    assert client.post("/ingest").status_code == 401
    assert client.post("/query/stream", json={"query": "test"}).status_code == 401
    assert client.get("/ingest/unknown", headers=AUTH).status_code == 404
    assert client.post("/query/stream", headers=AUTH, json={"query": "  "}).status_code == 422


def test_background_status_and_cleanup(service: tuple[TestClient, AsyncMock]) -> None:
    client, rt = service
    paths = []

    async def index(path: Path) -> str:
        assert (
            path.name == "source.pdf" and await asyncio.to_thread(path.read_bytes) == b"%PDF-test"
        )
        paths.append(path)
        return "doc"

    rt.index.side_effect = index
    files = {"file": ("../../source.pdf", b"%PDF-test", "application/pdf")}
    response = client.post("/ingest", headers=AUTH, files=files)
    assert response.status_code == 202 and response.json()["status"] == "queued"
    job = response.json()["job_id"]
    assert client.get(f"/ingest/{job}", headers=AUTH).json() == {
        "job_id": job,
        "status": "ready",
        "doc_id": "doc",
    }
    assert not paths[0].exists()
    rt.index.side_effect = ValueError("sensitive")
    job = client.post("/ingest", headers=AUTH, files=files).json()["job_id"]
    failed = client.get(f"/ingest/{job}", headers=AUTH)
    assert failed.json()["status"] == "failed" and "sensitive" not in failed.text


def test_upload_rejection(
    service: tuple[TestClient, AsyncMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, rt = service
    for _ in range(5):
        assert (
            client.post("/ingest", headers=AUTH, files={"file": ("x.pdf", b"bad")}).status_code
            == 415
        )
    monkeypatch.setattr(api, "MAX_BYTES", 6)
    assert (
        client.post("/ingest", headers=AUTH, files={"file": ("x.pdf", b"%PDF-123")}).status_code
        == 413
    )
    rt.index.assert_not_awaited()


def test_stream(service: tuple[TestClient, AsyncMock]) -> None:
    client, rt = service
    source = PageRef("doc", "a.pdf", "page", 3)
    claim = VerifiedClaim("A is true.", source, "c", 0.91)
    answer = Answer("verified", claim.cited, (claim,), 2, ["visual"])
    edge = Edge("A", "in", "B", "c")
    result = Result(Chunk(source, "c", "private context"), 1, 1, {}, (edge,))
    rt.agent.ask_with_evidence.return_value = (answer, [result])
    res = client.post("/query/stream", headers=AUTH, json={"query": "question"})
    assert res.headers["content-type"].startswith("text/event-stream")
    assert "content-encoding" not in res.headers
    assert "private context" not in res.text
    events = [
        (block.splitlines()[0][7:], json.loads(block.splitlines()[1][6:]))
        for block in res.text.strip().split("\r\n\r\n")
    ]
    assert "".join(data["text"] for name, data in events if name == "token") == answer.answer
    assert dict(events)["nli"]["entailment"] == 0.91
    assert dict(events)["graph_path"]["edges"][0]["predicate"] == "in"
    assert dict(events)["citation"]["source"]["page"] == 3
    assert events[-1][0] == "done" and events[-1][1]["attempts"] == 2


def test_stream_abstains_and_sanitizes_errors(service: tuple[TestClient, AsyncMock]) -> None:
    client, rt = service
    rt.agent.ask_with_evidence.return_value = (Answer("abstained", "discard", (), 3, []), [])
    res = client.post("/query/stream", headers=AUTH, json={"query": "test"})
    assert "event: abstained" in res.text and "event: token" not in res.text
    assert "discard" not in res.text
    rt.agent.ask_with_evidence.side_effect = RuntimeError("secret")
    res = client.post("/query/stream", headers=AUTH, json={"query": "test"})
    assert "event: error" in res.text and "secret" not in res.text
    assert "event: done" not in res.text


def test_api_requires_private_key() -> None:
    with pytest.raises(ValueError, match="CHAMPSEARCH_API_KEY"):
        api.APISettings(
            champsearch_api_key="", postgres_password="p", neo4j_password="n", qdrant_api_key="q"
        )


def test_api_openapi(service: tuple[TestClient, AsyncMock]) -> None:
    client, _ = service
    paths = client.get("/openapi.json").json()["paths"]
    assert "multipart/form-data" in paths["/ingest"]["post"]["requestBody"]["content"]
    stream = paths["/query/stream"]["post"]
    assert stream["security"] and "text/event-stream" in stream["responses"]["200"]["content"]


@pytest.mark.parametrize(
    ("accept", "expected"),
    [
        ("gzip, br", "br"),
        ("br;q=0,gzip", "gzip"),
        ("br;q=0.2,gzip;q=0.9", "gzip"),
        ("identity", None),
        ("*;q=0", None),
    ],
)
def test_compression(
    service: tuple[TestClient, AsyncMock], accept: str, expected: str | None
) -> None:
    client, _ = service
    response = client.get("/openapi.json", headers={"Accept-Encoding": accept})
    assert response.headers.get("content-encoding") == expected
    assert "Accept-Encoding" in response.headers["vary"]
    assert "/documents" in response.json()["paths"]


def test_library(service: tuple[TestClient, AsyncMock]) -> None:
    from io import BytesIO

    from PIL import Image
    from sqlalchemy.ext.asyncio import create_async_engine

    from champsearch.ingestion.pdf import Document, Page
    from champsearch.ingestion.store import Store

    client, rt = service
    doc = "1" * 64
    path = f"/documents/{doc}/pages/1/preview"
    for uri in (path, "/documents", "/session"):
        assert client.get(uri).status_code == 401
    assert client.get("/session", headers=AUTH).json() == {"library": False}
    assert client.get("/documents", headers=AUTH).status_code == 403
    assert client.get(path, headers=AUTH).status_code == 403
    engine = create_async_engine("sqlite+aiosqlite://")
    db = Store(engine)

    async def seed() -> None:
        await db.initialize()
        out = BytesIO()
        Image.new("RGB", (1600, 800), "red").save(out, format="PNG")
        for i, name in enumerate(["pending.pdf", "x%.pdf", "X2.pdf"]):
            identity = str(i) * 64
            await db.save(Document(identity, name, (Page(1, "", [], out.getvalue()),)))
            if i:
                async with db.indexing(identity):
                    pass

    assert client.portal
    client.portal.call(seed)
    rt.resources.store = db
    client.app.state.library = True
    try:
        for query in ["limit=0", "limit=49", "after=invalid"]:
            assert client.get("/documents?" + query, headers=AUTH).status_code == 422
        first = client.get("/documents?limit=1&q=x", headers=AUTH).json()
        assert first == {
            "items": [{"id": doc, "filename": "x%.pdf", "pages": 1}],
            "next_cursor": doc,
        }
        second = client.get("/documents?after=" + doc, headers=AUTH).json()
        assert second["next_cursor"] is None and second["items"][0]["id"] == "2" * 64
        assert len(client.get("/documents?q=%25", headers=AUTH).json()["items"]) == 1
        assert client.get(path.replace(doc, "0" * 64), headers=AUTH).status_code == 404
        for size, width in [("small", 320), ("medium", 720), ("large", 1440)]:
            response = client.get(path + "?size=" + size, headers=AUTH)
            assert response.headers["content-type"] == "image/webp"
            assert "content-encoding" not in response.headers
            with Image.open(BytesIO(response.content)) as image:
                assert image.size == (width, width // 2)
    finally:
        client.portal.call(engine.dispose)


@pytest.mark.parametrize("path", ["/", "/assets/app.js", "/assets/style.css", "/assets/art.js"])
def test_public_shell(service: tuple[TestClient, AsyncMock], path: str) -> None:
    client, _ = service
    response = client.get(path, headers={"Accept-Encoding": "br"})
    assert response.status_code == 200
    assert response.headers["content-encoding"] == "br"
    assert KEY not in response.text
    if path == "/":
        assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
        assert client.get("/assets/runtime.py").status_code == 404
