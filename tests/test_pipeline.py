import asyncio
import os
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from qdrant_client import AsyncQdrantClient
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import create_async_engine

from champsearch.indexing.models import TextVector
from champsearch.indexing.vectors import VectorIndex
from champsearch.ingest import ingest
from champsearch.ingestion.pdf import Document, Page, point_id
from champsearch.ingestion.store import Source, Store


class FakeEncoder:
    def text(self, texts: list[str]) -> list[TextVector]:
        return [TextVector([1.0, 0.0], [3], [0.8]) for _ in texts]

    def image(self, png: bytes) -> list[list[float]]:
        return [[1.0, 0.0], [0.0, 1.0]]


@pytest.mark.asyncio
async def test_partial_failure_retry_and_duplicate() -> None:
    engine = create_async_engine(os.getenv("CHAMP_TEST_DB", "sqlite+aiosqlite://"))
    db = Store(engine)
    client = AsyncQdrantClient(":memory:")
    vectors = VectorIndex(client, FakeEncoder(), "text", "pages", 2, 2)
    doc = Document(
        uuid4().hex,
        "x.pdf",
        (Page(1, "x" * 1601, [{"rows": 1}], b"png"), Page(2, "", [], b"image-only")),
    )
    graph = AsyncMock()
    try:
        await db.initialize()
        await vectors.initialize()
        await vectors.initialize()
        graph.write.side_effect = RuntimeError("graph unavailable")
        with pytest.raises(RuntimeError, match="unavailable"):
            await ingest(doc, db, vectors, graph)
        status = select(Source.status).where(Source.id == doc.id)
        async with db.sessions() as session:
            assert await session.scalar(status) == "pending"
        graph.write.side_effect = None
        await ingest(doc, db, vectors, graph)
        await ingest(doc, db, vectors, graph)
        assert graph.write.await_count == 3
        async with db.sessions() as session:
            assert await session.scalar(status) == "ready"
            queries: list[str] = []
            event.listen(
                engine.sync_engine,
                "before_cursor_execute",
                lambda conn, cursor, sql, *rest: queries.append(sql),
            )
            pages = [pair async for pair in db.pages(doc.id, session)]
        assert len(queries) == 2 and "png" not in queries[0]
        assert [row.ordinal for row in pages[0][1]] == [0, 1]
        assert [len(rows) for _, rows in pages] == [2, 0]
        assert pages[0][0].tables == [{"rows": 1}]
        assert pages[1][0].png == b"image-only"
        assert (await client.count("text")).count == 2
        assert (await client.count("pages")).count == 2
        chunk = (await client.retrieve("text", [point_id(doc.id, 1, 0)], with_vectors=True))[0]
        assert chunk.payload["page_id"] == pages[0][0].id
        assert chunk.vector["bm25"].indices == [3]
        assert chunk.vector["dense"] == [1.0, 0.0]
        visual = (await client.retrieve("pages", [point_id(doc.id, 2)], with_vectors=True))[0]
        assert visual.payload["page"] == 2
        assert visual.vector == [[1.0, 0.0], [0.0, 1.0]]
    finally:
        await client.close()
        await engine.dispose()


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("CHAMP_TEST_DB"), reason="requires disposable PostgreSQL")
async def test_concurrent_postgres_ingest() -> None:
    engine = create_async_engine(os.environ["CHAMP_TEST_DB"])
    db = Store(engine)
    index = AsyncMock()
    graph = AsyncMock()
    doc = Document(uuid4().hex, "race.pdf", (Page(1, "evidence", [], b"png"),))
    try:
        await db.initialize()
        await asyncio.gather(*(ingest(doc, db, index, graph) for _ in range(3)))
        index.write.assert_awaited_once()
        graph.write.assert_awaited_once()
    finally:
        await engine.dispose()
