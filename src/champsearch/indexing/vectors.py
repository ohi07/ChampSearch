"""Qdrant dense + BM25 chunks and MaxSim visual page multivectors."""

import asyncio
from typing import Protocol

from qdrant_client import AsyncQdrantClient
from qdrant_client import models as q

from champsearch.ingestion.store import Child, Parent

from .models import TextVector


class Encoder(Protocol):
    def text(self, texts: list[str]) -> list[TextVector]: ...
    def image(self, png: bytes) -> list[list[float]]: ...


class VectorIndex:
    def __init__(
        self,
        client: AsyncQdrantClient,
        encoder: Encoder,
        text: str,
        visual: str,
        dense_size: int = 1024,
        patch_size: int = 128,
    ) -> None:
        if text == visual:
            raise ValueError("Text and visual collections must be distinct")
        self.client = client
        self.encoder = encoder
        self.text = text
        self.visual = visual
        self.dense_size = dense_size
        self.patch_size = patch_size

    async def initialize(self) -> None:
        if not await self.client.collection_exists(self.text):
            await self.client.create_collection(
                self.text,
                vectors_config={
                    "dense": q.VectorParams(size=self.dense_size, distance=q.Distance.COSINE)
                },
                sparse_vectors_config={"bm25": q.SparseVectorParams(modifier=q.Modifier.IDF)},
            )
        if not await self.client.collection_exists(self.visual):
            await self.client.create_collection(
                self.visual,
                vectors_config=q.VectorParams(
                    size=self.patch_size,
                    distance=q.Distance.COSINE,
                    multivector_config=q.MultiVectorConfig(
                        comparator=q.MultiVectorComparator.MAX_SIM
                    ),
                    hnsw_config=q.HnswConfigDiff(m=0),
                ),
            )

    async def write(self, page: Parent, rows: list[Child]) -> None:
        payload = {"doc_id": page.doc_id, "page": page.number, "page_id": page.id}
        for offset in range(0, len(rows), 16):
            batch = rows[offset : offset + 16]
            vectors = await asyncio.to_thread(self.encoder.text, [r.text for r in batch])
            points = []
            for row, v in zip(batch, vectors, strict=True):
                if len(v.dense) != self.dense_size or len(v.indices) != len(v.values):
                    raise ValueError("Invalid text vector dimensions")
                points.append(
                    q.PointStruct(
                        id=row.id,
                        payload={**payload, "chunk_id": row.id, "text": row.text},
                        vector={
                            "dense": v.dense,
                            "bm25": q.SparseVector(indices=v.indices, values=v.values),
                        },
                    )
                )
            await self.client.upsert(self.text, points, wait=True)
        patches = await asyncio.to_thread(self.encoder.image, page.png)
        if not patches or any(len(p) != self.patch_size for p in patches):
            raise ValueError("Invalid ColPali patch dimensions")
        point = q.PointStruct(id=page.id, payload=payload, vector=patches)
        await self.client.upsert(self.visual, [point], wait=True)
