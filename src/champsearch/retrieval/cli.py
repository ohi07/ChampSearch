"""Read-only search over existing Phase 2 indexes."""

import argparse
import asyncio
import json
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import asdict, dataclass

import structlog
from neo4j import AsyncDriver, AsyncGraphDatabase
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import create_async_engine

from champsearch.ingest import Settings
from champsearch.ingestion.store import Store

from .fusion import Options
from .models import QueryModels
from .pipeline import Response, Retriever
from .sources import GraphSearch, VectorSearch


class SearchSettings(Settings):
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    retrieval_top_k: int = 25
    context_top_k: int = 5
    rrf_k: int = 60
    rrf_dense_weight: float = 1
    rrf_bm25_weight: float = 1
    rrf_visual_weight: float = 1
    rrf_graph_weight: float = 1
    retrieval_timeout: float = 120

    def options(self) -> Options:
        return Options(
            k=self.rrf_k,
            candidates=self.retrieval_top_k,
            contexts=self.context_top_k,
            dense=self.rrf_dense_weight,
            bm25=self.rrf_bm25_weight,
            visual=self.rrf_visual_weight,
            graph=self.rrf_graph_weight,
            timeout=self.retrieval_timeout,
        )


@dataclass
class Resources:
    store: Store
    client: AsyncQdrantClient
    driver: AsyncDriver
    models: QueryModels
    vectors: VectorSearch
    graph: GraphSearch

    def retriever(self, options: Options, *, rerank: bool = True) -> Retriever:
        sources = {
            "dense": self.vectors.dense,
            "bm25": self.vectors.bm25,
            "visual": self.vectors.visual,
            "graph": self.graph.search,
        }
        # Stable equal scores retain the original fused order for the dense baseline.
        return Retriever(self.store, sources, self.models.score if rerank else _keep_order, options)


def _keep_order(query: str, texts: list[str]) -> list[float]:
    return [0.0] * len(texts)


@asynccontextmanager
async def open_resources(cfg: SearchSettings) -> AsyncIterator[Resources]:
    async with AsyncExitStack() as stack:
        engine = create_async_engine(cfg.database_url())
        stack.push_async_callback(engine.dispose)
        client = AsyncQdrantClient(
            url=cfg.qdrant_url,
            api_key=cfg.qdrant_api_key.get_secret_value(),
            timeout=90,
            check_compatibility=False,
        )
        stack.push_async_callback(client.close)
        driver = AsyncGraphDatabase.driver(
            cfg.neo4j_uri, auth=(cfg.neo4j_user, cfg.neo4j_password.get_secret_value())
        )
        stack.push_async_callback(driver.close)
        models = QueryModels(
            cfg.dense_model, cfg.visual_model, cfg.reranker_model, cfg.model_device
        )
        vectors = VectorSearch(
            client, models, cfg.qdrant_text_collection, cfg.qdrant_visual_collection
        )
        graph = GraphSearch(driver, cfg.neo4j_database)
        yield Resources(Store(engine), client, driver, models, vectors, graph)


@asynccontextmanager
async def open_retriever(cfg: SearchSettings) -> AsyncIterator[Retriever]:
    """Share connections and lazy model instances across searches and retries."""
    async with open_resources(cfg) as resources:
        yield resources.retriever(cfg.options())


async def run(query: str, cfg: SearchSettings) -> Response:
    async with open_retriever(cfg) as retriever:
        return await retriever.search(query)


def main() -> None:
    parser = argparse.ArgumentParser(description="Return ranked source chunks as JSON")
    parser.add_argument("query")
    args = parser.parse_args()
    structlog.configure(
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.add_log_level,
            structlog.processors.JSONRenderer(),
        ],
    )
    try:
        cfg = SearchSettings()
        logging.getLogger().setLevel(cfg.log_level.upper())
        response = asyncio.run(run(args.query, cfg))
    except Exception as exc:
        structlog.get_logger().error("retrieval_failed", error=type(exc).__name__)
        raise SystemExit(1) from None
    print(json.dumps(asdict(response), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
