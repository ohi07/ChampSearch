import os
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy.ext.asyncio import create_async_engine

from champsearch.api.cache import RetrievalCache
from champsearch.ingestion.pdf import Document, Page
from champsearch.ingestion.store import Store
from champsearch.retrieval.pipeline import Chunk, PageRef, Response, Result

REF = PageRef("id", "file", "p", 1)
OK = Response([Result(Chunk(REF, "c", "evidence"), 1, 1, {"bm25": 1}, ())], [], [])


@pytest.mark.asyncio
async def test_cache_boundaries() -> None:
    redis, store, search = AsyncMock(), AsyncMock(), AsyncMock(return_value=OK)
    redis.get.return_value = None
    store.revision.return_value = "v1"
    cache = RetrievalCache(redis, store, search, b"secret", "model")
    assert await cache("private question") == OK
    name, value = redis.set.await_args.args
    assert "private" not in name and redis.set.await_args.kwargs == {"ex": 120}
    redis.get.return_value = value
    assert await cache("private question") == OK
    search.assert_awaited_once()
    for key, model in [(b"secret", "other"), (b"different", "model")]:
        assert await RetrievalCache(redis, store, search, key, model)("private question") == OK
    assert search.await_count == 3
    redis.get.return_value = b"corrupt"
    redis.set.side_effect = RedisError()
    assert await cache("private question") == OK
    redis.get.side_effect = TimeoutError()
    assert await cache("private question") == OK
    assert search.await_count == 5
    redis.reset_mock(side_effect=True)
    redis.get.return_value = None
    search.return_value = Response([], [], ["graph"])
    await cache("fallback")
    redis.set.assert_not_awaited()


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("CHAMP_TEST_REDIS"), reason="requires disposable Redis")
async def test_revision_tracks_only_commits() -> None:
    engine = create_async_engine(os.getenv("CHAMP_TEST_DB", "sqlite+aiosqlite://"))
    store = Store(engine)
    doc = Document(uuid4().hex, "sample.pdf", (Page(1, "example", [], b"image"),))
    search = AsyncMock(return_value=OK)
    try:
        await store.initialize()
        async with Redis.from_url(os.environ["CHAMP_TEST_REDIS"]) as redis:
            cache = RetrievalCache(redis, store, search, b"test", doc.id)
            await cache("q")
            await store.save(doc)
            with pytest.raises(RuntimeError):
                async with store.indexing(doc.id):
                    raise RuntimeError()
            assert await cache("q") == OK
            search.assert_awaited_once()
            async with store.indexing(doc.id):
                pass
            assert await cache("q") == OK
            async with store.indexing(doc.id) as duplicate:
                assert duplicate is None
            assert await cache("q") == OK
            assert search.await_count == 2
    finally:
        await engine.dispose()
