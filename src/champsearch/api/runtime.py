"""Single-worker service resources shared by ingestion and retrieval."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from openai import AsyncOpenAI
from pydantic import SecretStr, field_validator
from redis.asyncio import Redis
from sqlalchemy import text

from champsearch.agents.cli import AgentSettings
from champsearch.agents.graph import Agent
from champsearch.agents.llm import ChatModel
from champsearch.indexing.graph import GraphIndex, LLMExtractor
from champsearch.indexing.vectors import VectorIndex
from champsearch.ingest import ingest
from champsearch.ingestion.pdf import parse_pdf
from champsearch.retrieval.cli import Resources, open_resources
from champsearch.verification.nli_verifier import DebertaScorer, NLIVerifier

from .cache import RetrievalCache


class APISettings(AgentSettings):
    champsearch_library: bool = False
    redis_url: SecretStr | None = None
    champsearch_api_key: SecretStr

    @field_validator("champsearch_api_key")
    @classmethod
    def check_key(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value()
        if len(raw) < 32 or not raw.isascii() or not raw.isprintable() or raw.strip() != raw:
            raise ValueError("Set a new CHAMPSEARCH_API_KEY (32+ printable ASCII characters)")
        return value


@dataclass
class Runtime:
    resources: Resources
    agent: Agent
    vectors: VectorIndex
    graph: GraphIndex

    async def index(self, path: Path) -> str:
        doc = await parse_pdf(path)
        await ingest(doc, self.resources.store, self.vectors, self.graph)
        return doc.id

    async def health(self) -> None:
        async def sql() -> None:
            async with self.resources.store.sessions() as session:
                await session.execute(text("SELECT 1"))

        async with asyncio.timeout(5):
            await asyncio.gather(
                sql(),
                self.resources.driver.verify_connectivity(),
                self.resources.client.get_collections(),
            )


@asynccontextmanager
async def open_runtime(cfg: APISettings) -> AsyncIterator[Runtime]:
    async with (
        open_resources(cfg) as res,
        AsyncExitStack() as stack,
        AsyncOpenAI(
            base_url=cfg.llm_base_url,
            api_key=cfg.llm_api_key.get_secret_value(),
            timeout=120,
            max_retries=0,
        ) as client,
    ):
        vectors = VectorIndex(
            res.client, res.models, cfg.qdrant_text_collection, cfg.qdrant_visual_collection
        )
        graph = GraphIndex(res.driver, cfg.neo4j_database, LLMExtractor(client, cfg.llm_model))
        await res.store.initialize()
        await vectors.initialize()
        await graph.initialize()
        verifier = NLIVerifier(DebertaScorer(cfg.nli_model, cfg.model_device), cfg.nli_threshold)
        search = res.retriever(cfg.options()).search
        if cfg.redis_url and cfg.redis_url.get_secret_value():
            redis = Redis.from_url(
                cfg.redis_url.get_secret_value(),
                socket_connect_timeout=0.1,
                socket_timeout=0.1,
                decode_responses=False,
            )
            stack.push_async_callback(redis.aclose)
            search = RetrievalCache(
                redis,
                res.store,
                search,
                cfg.champsearch_api_key.get_secret_value().encode(),
                cfg.model_dump_json(),
            ).__call__
        agent = Agent(
            ChatModel(client, cfg.llm_model),
            search,
            verifier,
            cfg.max_query_retries,
            cfg.context_top_k,
        )
        yield Runtime(res, agent, vectors, graph)
