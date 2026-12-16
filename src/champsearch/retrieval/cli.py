"""Read-only search over existing Phase 2 indexes."""

import argparse
import asyncio
import json
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import asdict

import structlog
from neo4j import AsyncGraphDatabase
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


@asynccontextmanager
async def open_retriever(cfg: SearchSettings) -> AsyncIterator[Retriever]:
    """Share connections and lazy model instances across searches and retries."""
    options = cfg.options()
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
        sources = {
            "dense": vectors.dense,
            "bm25": vectors.bm25,
            "visual": vectors.visual,
            "graph": graph.search,
        }
        yield Retriever(Store(engine), sources, models.score, options)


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
