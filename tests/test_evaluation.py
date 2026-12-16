import hashlib
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from champsearch.agents.cli import AgentSettings
from champsearch.evaluation import (
    MODES,
    Case,
    GoldPage,
    Metrics,
    compare,
    load_cases,
    markdown,
    measure,
    validate_corpus,
)
from champsearch.ingest import ingest
from champsearch.ingestion.pdf import Document, Page, point_id
from champsearch.ingestion.store import Store
from champsearch.retrieval.cli import Resources
from champsearch.retrieval.sources import Hit
from champsearch.verification.nli_verifier import NLIVerifier


def test_metrics_and_markdown() -> None:
    a, b, c = ("d", 1), ("d", 2), ("d", 3)
    row = measure({a, b}, [c, a, a, c, c, b], [a, c], [0.6, 0.8])
    assert row == Metrics(0.5, 0.5, 0.5, 0.7, 1.0)
    empty = measure({a}, [], [], [])
    assert empty == Metrics(0, 0, 0, 0, 0)
    assert "| Dense | 0.2500 | 0.2500 | 0.2500 | 0.3500 | 0.5000 |" in markdown(
        {"Dense": [row, empty]}
    )
    with pytest.raises(ValueError):
        measure({a}, [a], [a], [float("nan")])


def test_golden_validation(tmp_path: Path) -> None:
    path = tmp_path / "gold.jsonl"
    data = {"question": "Where?", "relevant": [{"doc_id": "a" * 64, "page": 3}]}
    path.write_text(json.dumps(data))
    assert load_cases(path)[0].pages == {("a" * 64, 3)}
    for raw in [
        "",
        "{}",
        json.dumps(data) + "\n" + json.dumps(data),
        json.dumps({**data, "relevant": data["relevant"] * 2}),
    ]:
        path.write_text(raw)
        with pytest.raises(ValueError):
            load_cases(path)


@pytest.mark.asyncio
async def test_all_ablations_and_degraded_source() -> None:
    store = Store(create_async_engine(os.getenv("CHAMP_TEST_DB", "sqlite+aiosqlite://")))
    doc_id = hashlib.sha256(uuid4().bytes).hexdigest()
    doc = Document(doc_id, "a.pdf", (Page(1, "wrong", [], b""), Page(2, "correct", [], b"")))
    case = Case(question="Which?", relevant=[GoldPage(doc_id=doc_id, page=2)])
    wrong, right = [Hit(point_id(doc_id, n, 0)) for n in (1, 2)]
    try:
        await store.initialize()
        await store.save(doc)
        with pytest.raises(ValueError, match="not ready"):
            await validate_corpus(store, [case])
        await ingest(doc, store, AsyncMock(), AsyncMock())
        vectors = AsyncMock()
        vectors.dense.return_value = [wrong, right]
        vectors.bm25.return_value = [right]
        vectors.visual.return_value = [Hit(point_id(doc_id, 2))]
        graph = AsyncMock()
        graph.search.return_value = [right]
        models = Mock()
        models.score.side_effect = lambda q, texts: [float(t == "correct") for t in texts]
        resources = Resources(store, AsyncMock(), AsyncMock(), models, vectors, graph)
        model = AsyncMock()
        model.plan.return_value = ["Which?"]
        model.generate.return_value = '{"claims":[{"sentence":"Correct.","source":1}]}'
        cfg = AgentSettings(postgres_password="p", qdrant_api_key="q", neo4j_password="n")
        verifier = NLIVerifier(lambda pairs: [0.95])

        def evaluate(pairs: list[tuple[str, str]]) -> list[float]:
            return [float(text == "correct") for text, _ in pairs]

        table = await compare([case], cfg, resources, model, verifier, evaluate)
        assert table[MODES[0]] == [Metrics(1, 0.5, 0, 0, 1)]
        for name in MODES[1:]:
            assert table[name] == [Metrics(1, 1, 1, 1, 1)]
        assert models.score.call_count == 2
        assert vectors.dense.await_count == 3 and vectors.bm25.await_count == 2
        assert vectors.visual.await_count == graph.search.await_count == 1
        graph.search.side_effect = ConnectionError()
        with pytest.raises(RuntimeError, match="Degraded full"):
            await compare([case], cfg, resources, model, verifier, evaluate)
    finally:
        await store.engine.dispose()
