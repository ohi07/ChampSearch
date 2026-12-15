"""One-PDF ingestion command. No API or retrieval dependencies."""

import argparse
import asyncio
import logging
from contextlib import AsyncExitStack, aclosing
from pathlib import Path
from typing import Literal, Protocol

import structlog
from neo4j import AsyncGraphDatabase
from openai import AsyncOpenAI
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from qdrant_client import AsyncQdrantClient
from sqlalchemy import URL
from sqlalchemy.ext.asyncio import create_async_engine

from .indexing.graph import GraphIndex, LLMExtractor
from .indexing.models import Encoders
from .indexing.vectors import VectorIndex
from .ingestion.pdf import Document, parse_pdf
from .ingestion.store import Child, Parent, Store

log = structlog.get_logger()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    postgres_user: str = "champsearch"
    postgres_password: SecretStr
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "champsearch"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr
    qdrant_text_collection: str = "champsearch_text"
    qdrant_visual_collection: str = "champsearch_visual"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr
    neo4j_database: str = "neo4j"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: SecretStr = SecretStr("ollama")
    llm_model: str = "qwen2.5:7b"
    dense_model: str = "BAAI/bge-m3"
    sparse_mode: Literal["bm25"] = "bm25"
    visual_model: str = "vidore/colpali-v1.3-merged"
    model_device: str = "auto"
    log_level: str = "INFO"

    def database_url(self) -> URL:
        return URL.create(
            "postgresql+asyncpg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )


class Index(Protocol):
    async def write(self, page: Parent, rows: list[Child]) -> None: ...


async def ingest(doc: Document, store: Store, vectors: Index, graph: Index) -> None:
    await store.save(doc)
    async with store.indexing(doc.id) as session:
        if session is None:
            await log.ainfo("already_indexed", doc_id=doc.id)
            return
        async with aclosing(store.pages(doc.id, session)) as pages:
            async for page, rows in pages:
                await vectors.write(page, rows)
                await graph.write(page, rows)
                await log.ainfo("page_indexed", doc_id=doc.id, page=page.number, chunks=len(rows))
    await log.ainfo("document_ready", doc_id=doc.id, pages=len(doc.pages))


async def run(path: Path, cfg: Settings) -> None:
    async with AsyncExitStack() as stack:
        engine = create_async_engine(cfg.database_url(), pool_pre_ping=True)
        stack.push_async_callback(engine.dispose)
        db = Store(engine)
        client = AsyncQdrantClient(
            url=cfg.qdrant_url, api_key=cfg.qdrant_api_key.get_secret_value(), timeout=90
        )
        stack.push_async_callback(client.close)
        driver = AsyncGraphDatabase.driver(
            cfg.neo4j_uri, auth=(cfg.neo4j_user, cfg.neo4j_password.get_secret_value())
        )
        stack.push_async_callback(driver.close)
        llm = AsyncOpenAI(
            base_url=cfg.llm_base_url, api_key=cfg.llm_api_key.get_secret_value(), timeout=120
        )
        stack.push_async_callback(llm.close)
        vectors = VectorIndex(
            client,
            Encoders(cfg.dense_model, cfg.visual_model, cfg.model_device),
            cfg.qdrant_text_collection,
            cfg.qdrant_visual_collection,
        )
        graph = GraphIndex(driver, cfg.neo4j_database, LLMExtractor(llm, cfg.llm_model))
        await db.initialize()
        await vectors.initialize()
        await graph.initialize()
        await ingest(await parse_pdf(path), db, vectors, graph)


def main() -> None:
    parser = argparse.ArgumentParser(description="Index one trusted local PDF")
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args()
    cfg = Settings()
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelNamesMapping()[cfg.log_level.upper()]
        ),
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.add_log_level,
            structlog.processors.JSONRenderer(),
        ],
    )
    try:
        asyncio.run(run(args.pdf, cfg))
    except Exception as exc:
        log.error("ingestion_failed", error_type=type(exc).__name__)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
