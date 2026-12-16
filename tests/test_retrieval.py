import asyncio
import os
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, Mock, patch
from uuid import uuid4

import pytest
import pytest_asyncio
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import create_async_engine

from champsearch.indexing.models import TextVector
from champsearch.indexing.vectors import VectorIndex
from champsearch.ingest import ingest
from champsearch.ingestion.pdf import Document, Page, point_id
from champsearch.ingestion.store import Store
from champsearch.retrieval import Options, Retriever, weighted_rrf
from champsearch.retrieval.cli import SearchSettings
from champsearch.retrieval.models import QueryModels
from champsearch.retrieval.sources import Edge, GraphSearch, Hit, VectorSearch


@pytest_asyncio.fixture
async def store() -> AsyncIterator[Store]:
    engine = create_async_engine(os.getenv("CHAMP_TEST_DB", "sqlite+aiosqlite://"))
    db = Store(engine)
    try:
        await db.initialize()
        yield db
    finally:
        await engine.dispose()


def test_weighted_fusion() -> None:
    rankings = {"dense": ["a", "a", "b"], "graph": ["b", "a"], "visual": ["c"]}
    fused = weighted_rrf(rankings, {"dense": 1, "graph": 2, "visual": 0})
    assert [f.chunk_id for f in fused] == ["b", "a"]
    assert fused[0].score == pytest.approx(1 / 62 + 2 / 61)
    assert fused[0].ranks == {"dense": 2, "graph": 1}
    tied = weighted_rrf({"d": ["b", "a"], "g": ["a", "b"]}, {"d": 1, "g": 1})
    assert [f.chunk_id for f in tied] == ["a", "b"]


def test_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RRF_VISUAL_WEIGHT", "0.3")
    cfg = SearchSettings(postgres_password="p", neo4j_password="n", qdrant_api_key="q")
    assert cfg.options().visual == 0.3
    with pytest.raises(ValueError):
        Options(dense=-1)
    with pytest.raises(ValueError):
        Options(bm25=float("nan"))
    with pytest.raises(ValueError):
        Options(contexts=26)
    with pytest.raises(ValueError):
        Options(dense=0, bm25=0, visual=0, graph=0)


@pytest.mark.asyncio
async def test_concurrent_25_to_5(store: Store) -> None:
    doc = Document(
        uuid4().hex, "report.pdf", tuple(Page(n, f"paragraph {n}", [], b"") for n in range(1, 31))
    )
    await ingest(doc, store, AsyncMock(), AsyncMock())
    barrier = asyncio.Barrier(4)
    started = []

    async def fetch(query: str, limit: int) -> list[Hit]:
        assert query == "report"
        started.append(limit)
        await asyncio.wait_for(barrier.wait(), timeout=2)
        return [Hit(point_id(doc.id, i, 0)) for i in range(1, 31)]

    score = Mock(return_value=list(range(25)))
    result = await Retriever(store, dict.fromkeys(Options().weights, fetch), score).search(
        " report "
    )
    assert started == [50] * 4
    assert not result.unavailable
    assert len(score.call_args.args[1]) == 25
    assert [r.chunk.source.page for r in result.results] == [25, 24, 23, 22, 21]
    assert result.results[0].chunk.source.filename == "report.pdf"


@pytest.mark.asyncio
async def test_index_to_search(store: Store) -> None:
    client = AsyncQdrantClient(":memory:")
    encoder = Mock()
    encoder.image.return_value = [[1.0, 0.0], [0.0, 1.0]]
    encoder.text.return_value = [TextVector([1.0, 0.0], [7], [1.0])]
    encoder.dense_query.return_value = [1.0, 0.0]
    encoder.sparse_query.return_value = ([7], [1.0])
    encoder.visual_query.return_value = [[1.0, 0.0], [0.0, 1.0]]
    writer = VectorIndex(client, encoder, "text", "visual", 2, 2)
    doc = Document(
        uuid4().hex,
        "notes.pdf",
        (Page(1, "Dhaka in Bangladesh", [], b"pix"), Page(2, "", [], b"chart")),
    )
    try:
        await writer.initialize()
        await ingest(doc, store, writer, AsyncMock())
        reader = VectorSearch(client, encoder, "text", "visual")
        graph = AsyncMock(side_effect=ConnectionError)
        result = await Retriever(
            store,
            {"dense": reader.dense, "bm25": reader.bm25, "visual": reader.visual, "graph": graph},
            lambda q, t: [0.9],
        ).search("Dhaka")
        assert result.unavailable == ["graph"]
        assert [p.page for p in result.image_only] == [2]
        (hit,) = result.results
        assert hit.ranks == {"dense": 1, "bm25": 1, "visual": 1}
        assert hit.chunk.chunk_id == point_id(doc.id, 1, 0)
        assert hit.chunk.text == "Dhaka in Bangladesh"
        encoder.sparse_query.return_value = ([], [])
        assert await reader.bm25("the", 5) == []
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_pending_and_orphan_paths(store: Store) -> None:
    doc = Document(uuid4().hex, "ok.pdf", (Page(1, "one", [], b""), Page(2, "two", [], b"")))
    pending = Document(uuid4().hex, "hidden.pdf", (Page(1, "hidden", [], b""),))
    await ingest(doc, store, AsyncMock(), AsyncMock())
    await store.save(pending)
    a, b, p = point_id(doc.id, 1, 0), point_id(doc.id, 2, 0), point_id(pending.id, 1, 0)
    edge1 = Edge("A", "in", "B", a)
    edge2 = Edge("B", "in", "C", b)
    graph = AsyncMock(return_value=[Hit(b, (Edge("X", "hidden", "B", p), edge2))])
    dense = AsyncMock(return_value=[Hit(p), Hit("orphan")])
    scorer = Mock(return_value=[1.0])
    search = Retriever(store, {"dense": dense, "graph": graph}, scorer, Options(bm25=0, visual=0))
    assert not (await search.search("A")).results
    scorer.assert_not_called()
    graph.return_value = [Hit(b, (edge1, edge2))]
    result = await search.search("A")
    assert result.results[0].path == (edge1, edge2)
    assert result.results[0].chunk.text == "two"


@pytest.mark.asyncio
async def test_visual_selects_matching_chunk(store: Store) -> None:
    doc = Document(uuid4().hex, "chart.pdf", (Page(1, "x" * 1600 + "needle", [], b""),))
    await ingest(doc, store, AsyncMock(), AsyncMock())
    visual = AsyncMock(return_value=[Hit(point_id(doc.id, 1))])
    opts = Options(dense=0, graph=0, bm25=0)
    result = await Retriever(store, {"visual": visual}, lambda q, t: [1.0], opts).search("needle")
    assert result.results[0].chunk.text == "needle"
    assert result.results[0].ranks == {"visual": 1}


@pytest.mark.asyncio
async def test_graph_parameters() -> None:
    driver = AsyncMock()
    facts = [
        dict(subject="New York", predicate="in", object="USA", chunk_id="1"),
        dict(subject="USA", predicate="in", object="America", chunk_id="2"),
    ]
    driver.execute_query.return_value = ([{"facts": facts}], None, None)
    graph = GraphSearch(driver, "neo4j")
    hits = await graph.search("Where is New York?", 10)
    assert hits[0].id == "2" and len(hits[0].path) == 2
    call = driver.execute_query.await_args
    assert "new york" in call.kwargs["parameters_"]["keys"]
    assert "New York" not in call.args[0] and "FACT*1..2" in call.args[0]
    assert not await graph.search("?!", 10)
    driver.execute_query.assert_awaited_once()


@pytest.mark.asyncio
async def test_failure_modes(store: Store) -> None:
    async def slow(query: str, limit: int) -> list[Hit]:
        await asyncio.sleep(5)
        return []

    opts = Options(bm25=0, visual=0, timeout=0.05)
    graph = AsyncMock(return_value=[])
    retriever = Retriever(store, {"dense": slow, "graph": graph}, Mock(), opts)
    assert (await retriever.search("q")).unavailable == ["dense"]
    graph.side_effect = RuntimeError()
    with pytest.raises(RuntimeError, match="All enabled"):
        await retriever.search("q")
    with pytest.raises(ValueError, match="empty"):
        await retriever.search("  ")


@pytest.mark.asyncio
@pytest.mark.parametrize("scores", [[], [float("nan")]])
async def test_bad_scores(store: Store, scores: list[float]) -> None:
    doc = Document(uuid4().hex, "file.pdf", (Page(1, "one", [], b""),))
    await ingest(doc, store, AsyncMock(), AsyncMock())
    source = AsyncMock(return_value=[Hit(point_id(doc.id, 1, 0))])
    retriever = Retriever(
        store, {"dense": source}, lambda q, t: scores, Options(bm25=0, visual=0, graph=0)
    )
    with pytest.raises(ValueError, match="cross-encoder"):
        await retriever.search("query")


def test_query_models() -> None:
    models = QueryModels("d", "v", "r", "cpu")
    dense, sparse, processor, reranker = Mock(), Mock(), Mock(), Mock()
    dense.encode.return_value = [Mock(tolist=lambda: [1.0])]
    sparse.query_embed.return_value = [
        Mock(indices=Mock(tolist=lambda: [2]), values=Mock(tolist=lambda: [1.0]))
    ]
    processor.process_queries.return_value.to.return_value = {"tokens": 1}
    tensor = Mock()
    tensor.float.return_value.cpu.return_value.tolist.return_value = [[0.5]]
    reranker.predict.return_value = [0.5, 0.8]
    models.__dict__.update(
        dense=dense,
        sparse=sparse,
        reranker=reranker,
        colpali=(Mock(return_value=[tensor]), processor),
    )
    assert models.dense_query("q") == [1.0]
    assert models.sparse_query("q") == ([2], [1.0])
    sparse.embed.assert_not_called()
    with patch.dict("sys.modules", {"torch": MagicMock()}):
        assert models.visual_query("q") == [[0.5]]
    assert models.score("q", ["a", "b"]) == [0.5, 0.8]
    assert reranker.predict.call_args.args[0] == [("q", "a"), ("q", "b")]
