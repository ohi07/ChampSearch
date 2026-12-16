"""Async, read-only adapters. Only stable IDs cross from indexes into SQL hydration."""

import asyncio
import re
from dataclasses import dataclass
from typing import Protocol

from neo4j import AsyncDriver, RoutingControl
from qdrant_client import AsyncQdrantClient
from qdrant_client import models as q


class QueryEncoder(Protocol):
    def dense_query(self, query: str) -> list[float]: ...
    def sparse_query(self, query: str) -> tuple[list[int], list[float]]: ...
    def visual_query(self, query: str) -> list[list[float]]: ...


@dataclass(frozen=True)
class Edge:
    subject: str
    predicate: str
    object: str
    chunk_id: str


@dataclass(frozen=True)
class Hit:
    id: str
    path: tuple[Edge, ...] = ()


class VectorSearch:
    def __init__(
        self, client: AsyncQdrantClient, models: QueryEncoder, text: str, visual: str
    ) -> None:
        self.client = client
        self.models = models
        self.text = text
        self.pages = visual

    async def dense(self, query: str, limit: int) -> list[Hit]:
        vector = await asyncio.to_thread(self.models.dense_query, query)
        result = await self.client.query_points(
            self.text, query=vector, using="dense", limit=limit, with_payload=False
        )
        return [Hit(str(p.id)) for p in result.points]

    async def bm25(self, query: str, limit: int) -> list[Hit]:
        ids, weights = await asyncio.to_thread(self.models.sparse_query, query)
        if not ids:
            return []
        result = await self.client.query_points(
            self.text,
            query=q.SparseVector(indices=ids, values=weights),
            using="bm25",
            limit=limit,
            with_payload=False,
        )
        return [Hit(str(p.id)) for p in result.points]

    async def visual(self, query: str, limit: int) -> list[Hit]:
        matrix = await asyncio.to_thread(self.models.visual_query, query)
        result = await self.client.query_points(
            self.pages, query=matrix, limit=limit, with_payload=False
        )
        return [Hit(str(p.id)) for p in result.points]


def entity_keys(query: str) -> list[str]:
    """Use the same case folding as ingestion; bound the number of exact index lookups."""
    tokens = re.findall(r"[\w]+(?:[-.'\u2019&/+][\w]+)*", query.casefold())[:64]
    return sorted(
        {" ".join(tokens[i : i + n]) for n in range(1, 6) for i in range(len(tokens) - n + 1)}
    )


# Traverse in either direction but keep each stored fact's original orientation.
_PATHS = """
UNWIND $keys AS key
MATCH (seed:Entity {key:key})
WITH seed ORDER BY size(seed.key) DESC, seed.key LIMIT 12
MATCH p=(seed)-[:FACT*1..2]-(target:Entity)
WHERE target <> seed
WITH p, seed, target, relationships(p) AS edges
ORDER BY length(p), size(seed.key) DESC, seed.key, target.key,
         [r IN edges | r.chunk_id], [r IN edges | r.predicate]
LIMIT $limit
RETURN [r IN edges | {subject:startNode(r).name, predicate:r.predicate,
        object:endNode(r).name, chunk_id:r.chunk_id}] AS facts
"""


class GraphSearch:
    def __init__(self, driver: AsyncDriver, database: str) -> None:
        self.driver = driver
        self.database = database

    async def search(self, query: str, limit: int) -> list[Hit]:
        keys = entity_keys(query)
        if not keys:
            return []
        records, _, _ = await self.driver.execute_query(
            _PATHS,
            parameters_={"keys": keys, "limit": limit * 3},
            database_=self.database,
            routing_=RoutingControl.READ,
        )
        hits: list[Hit] = []
        for record in records:
            path = tuple(Edge(**fact) for fact in record["facts"])
            if path:
                hits.append(Hit(path[-1].chunk_id, path))
        return hits
