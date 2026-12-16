"""Collect independent rankings, validate evidence, fuse by chunk and rerank."""

import asyncio
import math
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass

import structlog
from sqlalchemy import Nullable, or_, select

from champsearch.ingestion.store import Child, Parent, Source, Store

from .fusion import Options, weighted_rrf
from .sources import Edge, Hit

Search = Callable[[str, int], Awaitable[list[Hit]]]
Scorer = Callable[[str, list[str]], list[float]]
log = structlog.get_logger()


@dataclass(frozen=True)
class PageRef:
    doc_id: str
    filename: str
    page_id: str
    page: int


@dataclass(frozen=True)
class Chunk:
    source: PageRef
    chunk_id: str
    text: str


@dataclass(frozen=True)
class Result:
    chunk: Chunk
    score: float
    fusion_score: float
    ranks: dict[str, int]
    path: tuple[Edge, ...]


@dataclass(frozen=True)
class Response:
    results: list[Result]
    image_only: list[PageRef]
    unavailable: list[str]


async def _resolve(
    store: Store, hits: dict[str, list[Hit]]
) -> tuple[dict[str, Chunk], dict[str, PageRef]]:
    """Resolve IDs in one snapshot, without fetching images or trusting cached text."""
    pages = {h.id for h in hits.get("visual", [])}
    ids = {h.id for name, group in hits.items() if name != "visual" for h in group}
    ids.update(edge.chunk_id for h in hits.get("graph", []) for edge in h.path)
    chunks: dict[str, Chunk] = {}
    images: dict[str, PageRef] = {}
    if not pages and not ids:
        return chunks, images
    stmt = (
        select(
            Source.id,
            Source.filename,
            Parent.id,
            Parent.number,
            Nullable(Child.id),
            Nullable(Child.text),
        )
        .select_from(Parent)
        .join(Source, Parent.doc_id == Source.id)
        .outerjoin(Child, Child.parent_id == Parent.id)
        .where(Source.status == "ready", or_(Child.id.in_(ids), Parent.id.in_(pages)))
        .order_by(Parent.id, Child.ordinal)
    )
    async with store.sessions() as session:
        for doc, filename, pid, number, cid, text in await session.execute(stmt):
            ref = PageRef(doc, filename, pid, number)
            if cid is None or text is None:
                images[pid] = ref
            else:
                chunks[cid] = Chunk(ref, cid, text)
    return chunks, images


def _rankings(
    query: str, hits: dict[str, list[Hit]], chunks: dict[str, Chunk], options: Options
) -> tuple[dict[str, list[str]], dict[str, tuple[Edge, ...]]]:
    rankings: dict[str, list[str]] = {}
    paths: dict[str, tuple[Edge, ...]] = {}
    for name, group in hits.items():
        if name == "visual":
            continue
        ids: list[str] = []
        for hit in group:
            if hit.id not in chunks or any(e.chunk_id not in chunks for e in hit.path):
                continue
            if hit.path:
                paths.setdefault(hit.id, hit.path)
            ids.append(hit.id)
        rankings[name] = ids
    # A visual page casts one vote, not one for each child. Prefer its strongest
    # text/graph hit. Without one, use query term overlap then document order.
    if hits.get("visual"):
        preferred: dict[str, str] = {}
        for fused in weighted_rrf(rankings, options.weights, options.k):
            preferred.setdefault(chunks[fused.chunk_id].source.page_id, fused.chunk_id)
        terms = set(re.findall(r"\w+", query.casefold()))
        best: dict[str, int] = {}
        fallback: dict[str, str] = {}
        for chunk in chunks.values():
            pid = chunk.source.page_id
            if pid not in preferred:
                overlap = len(terms.intersection(re.findall(r"\w+", chunk.text.casefold())))
                if overlap > best.get(pid, -1):
                    best[pid] = overlap
                    fallback[pid] = chunk.chunk_id
        preferred.update(fallback)
        rankings["visual"] = [preferred[h.id] for h in hits["visual"] if h.id in preferred]
    return rankings, paths


class Retriever:
    def __init__(
        self,
        store: Store,
        sources: Mapping[str, Search],
        score: Scorer,
        options: Options | None = None,
    ) -> None:
        self.store = store
        self.options = options or Options()
        self.score = score
        self.sources = {n: sources[n] for n, w in self.options.weights.items() if w > 0}

    async def _fetch(self, name: str, query: str) -> list[Hit] | None:
        try:
            async with asyncio.timeout(self.options.timeout):
                return await self.sources[name](query, self.options.candidates * 2)
        except Exception as exc:
            await log.awarning("retrieval_source_failed", source=name, error=type(exc).__name__)
            return None

    async def search(self, query: str) -> Response:
        query = query.strip()
        if not query:
            raise ValueError("Query cannot be empty")
        batches = await asyncio.gather(*(self._fetch(n, query) for n in self.sources))
        hits = {n: b for n, b in zip(self.sources, batches, strict=True) if b is not None}
        unavailable = [n for n in self.sources if n not in hits]
        if not hits:
            raise RuntimeError("All enabled retrieval sources failed")
        chunks, images = await _resolve(self.store, hits)
        rankings, paths = _rankings(query, hits, chunks, self.options)
        fused = weighted_rrf(rankings, self.options.weights, self.options.k)[
            : self.options.candidates
        ]
        image_ids = dict.fromkeys(h.id for h in hits.get("visual", []) if h.id in images)
        refs = [images[pid] for pid in image_ids][: self.options.contexts]
        if not fused:
            return Response([], refs, unavailable)
        texts = [chunks[f.chunk_id].text for f in fused]
        scores = await asyncio.to_thread(self.score, query, texts)
        if len(scores) != len(fused) or not all(math.isfinite(x) for x in scores):
            raise ValueError("Invalid cross-encoder response")
        results = [
            Result(chunks[f.chunk_id], score, f.score, f.ranks, paths.get(f.chunk_id, ()))
            for f, score in zip(fused, scores, strict=True)
        ]
        results.sort(key=lambda r: -r.score)
        return Response(results[: self.options.contexts], refs, unavailable)
