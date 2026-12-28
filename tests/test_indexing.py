from io import BytesIO
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from PIL import Image
from pydantic import ValidationError

from champsearch.indexing.graph import GraphIndex, LLMExtractor, Triple
from champsearch.indexing.models import Encoders, TextVector
from champsearch.indexing.vectors import VectorIndex
from champsearch.ingest import Settings
from champsearch.ingestion.store import Child, Parent


@pytest.mark.asyncio
async def test_graph_output_validation() -> None:
    client = MagicMock()
    create = client.chat.completions.create = AsyncMock()
    message = NS(
        content='{"triples":[{"subject":"Paris","predicate":"in","object":"France"},'
        '{"subject":"Fake","predicate":"in","object":"France"}]}'
    )
    create.return_value = NS(choices=[NS(message=message)])
    extractor = LLMExtractor(client, "local")
    assert await extractor.extract("Paris in France") == [
        Triple(subject="Paris", predicate="in", object="France")
    ]
    message.content = "not JSON"
    with pytest.raises(ValidationError):
        await extractor.extract("text")
    message.content = None
    with pytest.raises(ValueError, match="Empty"):
        await extractor.extract("text")


@pytest.mark.asyncio
async def test_graph_transaction_and_provenance() -> None:
    driver = MagicMock()
    driver.execute_query = AsyncMock()
    session = driver.session.return_value.__aenter__.return_value
    tx = AsyncMock()
    extractor = AsyncMock()
    extractor.extract.side_effect = [
        [Triple(subject="Paris", predicate="is in", object="France")],
        [],
    ]
    graph = GraphIndex(driver, "neo4j", extractor)
    await graph.initialize()
    assert driver.execute_query.await_count == 2
    await graph.write(
        Parent(id="p", doc_id="d", number=4),
        [Child(id="c", text="Paris is in France"), Child(id="b", text="none")],
    )
    session.execute_write.assert_awaited_once()
    fn, params = session.execute_write.await_args.args
    await fn(tx, params)
    assert tx.run.await_count == 2
    query, data = tx.run.await_args.args
    assert "Paris" not in query
    assert data["rows"][1] == {"chunk": "b", "facts": []}
    assert data["rows"][0]["facts"][0]["s"] == "paris"
    assert (data["doc"], data["page"], data["parent"], data["rows"][0]["chunk"]) == (
        "d",
        4,
        "p",
        "c",
    )


def test_model_adapters() -> None:
    enc = Encoders("dense", "visual", "cpu")
    dense = Mock()
    dense.encode.return_value = [Mock(tolist=lambda: [1.0])]
    sparse = Mock()
    sparse.embed.return_value = [
        NS(indices=Mock(tolist=lambda: [4]), values=Mock(tolist=lambda: [0.7]))
    ]
    enc.__dict__.update(dense=dense, sparse=sparse)
    assert enc.text(["word"]) == [TextVector([1.0], [4], [0.7])]
    model, processor = Mock(), Mock()
    processor.process_images.return_value.to.return_value = {"pixels": 1}
    tensor = Mock()
    tensor.float.return_value.cpu.return_value.tolist.return_value = [[0.1]]
    model.return_value = [tensor]
    enc.__dict__["colpali"] = (model, processor)
    png = BytesIO()
    Image.new("RGB", (2, 2)).save(png, format="PNG")
    with patch.dict("sys.modules", {"torch": MagicMock()}):
        assert enc.image(png.getvalue()) == [[0.1]]
    model.assert_called_once_with(pixels=1)


@pytest.mark.asyncio
async def test_invalid_dimensions_do_not_write() -> None:
    encoder = Mock()
    encoder.image.return_value = []
    client = AsyncMock()
    vectors = VectorIndex(client, encoder, "text", "images")
    with pytest.raises(ValueError, match="patch"):
        await vectors.write(Parent(id="p", doc_id="d", number=1, png=b""), [])
    client.upsert.assert_not_awaited()


def test_password_is_not_url_interpolated() -> None:
    cfg = Settings(postgres_password="p@ss:/?", neo4j_password="x", qdrant_api_key="y")
    assert cfg.database_url().password == "p@ss:/?"
    assert "p@ss" not in repr(cfg)
