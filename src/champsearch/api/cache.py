"""Optional, authenticated cache of retrieval results, never answers or verification."""

import asyncio
import hashlib
import hmac
from collections.abc import Awaitable, Callable

import structlog
from pydantic import TypeAdapter, ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from champsearch.ingestion.store import Store
from champsearch.retrieval.pipeline import Response

log = structlog.get_logger()
codec = TypeAdapter(Response)
Search = Callable[[str], Awaitable[Response]]


class RetrievalCache:
    def __init__(self, redis: Redis, store: Store, search: Search, key: bytes, config: str):
        self.redis = redis
        self.store = store
        self.search = search
        self.secret = hmac.digest(key, b"retrieval:v1:" + config.encode(), "sha256")
        self.namespace = hashlib.sha256(self.secret).hexdigest()[:32]

    def sign(self, name: str, data: bytes) -> bytes:
        return hmac.digest(self.secret, name.encode() + data, "sha256")

    async def __call__(self, query: str) -> Response:
        # A racing fill after a write can only repopulate its old namespace.
        revision = await self.store.revision()
        digest = hmac.digest(self.secret, query.encode(), "sha256").hex()
        name = f"champsearch:v1:{self.namespace}:{revision}:search:{digest}"
        try:
            async with asyncio.timeout(0.15):
                raw = await self.redis.get(name)
        except (RedisError, OSError):
            await log.awarning("cache_read_unavailable")
            return await self.search(query)
        if isinstance(raw, bytes) and raw:
            tag, data = raw[:32], raw[32:]
            if hmac.compare_digest(tag, self.sign(name, data)):
                try:
                    return codec.validate_json(data)
                except ValidationError:
                    pass
            await log.awarning("cache_invalid_entry")

        response = await self.search(query)
        if not response.unavailable and response.results:
            data = codec.dump_json(response)
            try:
                async with asyncio.timeout(0.15):
                    await self.redis.set(name, self.sign(name, data) + data, ex=120)
            except (RedisError, OSError):
                await log.awarning("cache_write_unavailable")
        return response
