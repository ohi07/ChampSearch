import json
from dataclasses import asdict
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from champsearch.agents.cli import AgentSettings
from champsearch.agents.graph import Agent
from champsearch.agents.llm import ChatModel
from champsearch.retrieval.pipeline import Chunk, PageRef, Response, Result
from champsearch.verification.nli_verifier import NLIVerifier

DRAFT = '{"claims":[{"sentence":"A is true.","source":1}]}'


def response(*names: str) -> Response:
    return Response(
        [
            Result(
                Chunk(PageRef(name, "file.pdf", name, 3), name, name + " is true."),
                1.0,
                0.01,
                {},
                (),
            )
            for name in names
        ],
        [],
        [],
    )


@pytest.mark.asyncio
async def test_subqueries_and_deduplication() -> None:
    model = AsyncMock()
    model.plan.return_value = ["one", "two"]
    model.generate.return_value = DRAFT
    search = AsyncMock(side_effect=[response("A", "B", "C"), response("D", "A", "E")])
    result = await Agent(model, search, NLIVerifier(lambda pairs: [0.9]), context_limit=3).ask("Q")
    assert result.status == "verified" and result.attempts == 1
    assert result.answer == "A is true. [A:3]"
    assert [c.chunk_id for c in model.generate.await_args.args[1]] == ["A", "D", "B"]
    assert search.await_count == 2


@pytest.mark.asyncio
async def test_rewrite_replaces_old_evidence() -> None:
    model = AsyncMock()
    model.plan.side_effect = [["first"], ["rewrite"]]
    model.generate.return_value = DRAFT
    first = response("B")
    first.unavailable.append("graph")
    search = AsyncMock(side_effect=[first, response("A")])
    scorer = Mock(side_effect=[[0.1], [0.95]])
    answer = await Agent(model, search, NLIVerifier(scorer)).ask("Original question")
    assert answer.attempts == 2 and answer.claims[0].chunk_id == "A"
    assert answer.unavailable == ["graph"]
    assert [c.args[0] for c in model.generate.await_args_list] == ["Original question"] * 2
    model.plan.assert_awaited_with("Original question", ["first"])
    assert [c.args[0][0][0] for c in scorer.call_args_list] == ["B is true.", "A is true."]


@pytest.mark.asyncio
@pytest.mark.parametrize("retries", [0, 1, 2])
async def test_rejected_answer_never_exposed(retries: int) -> None:
    model = AsyncMock()
    model.plan.return_value = ["q"]
    model.generate.return_value = DRAFT
    search = AsyncMock(return_value=response("B"))
    result = await Agent(model, search, NLIVerifier(lambda pairs: [0.74]), retries).ask("Q")
    assert result.status == "abstained" and not result.claims
    assert result.attempts == search.await_count == model.plan.await_count == retries + 1
    assert "A is true" not in json.dumps(asdict(result))


@pytest.mark.asyncio
async def test_empty_retrieval_skips_generation() -> None:
    model = AsyncMock()
    model.plan.return_value = ["q"]
    scorer = Mock()
    agent = Agent(model, AsyncMock(return_value=response()), NLIVerifier(scorer))
    result = await agent.ask("Q")
    assert result.status == "abstained" and result.attempts == 3
    scorer.assert_not_called()
    model.generate.assert_not_awaited()
    with pytest.raises(ValueError):
        await agent.ask("   ")


@pytest.mark.asyncio
async def test_chat_json_and_truncated_reply() -> None:
    client = MagicMock()
    create = client.chat.completions.create = AsyncMock()
    choice = NS(message=NS(content='{"queries":["A","A","B"]}'), finish_reason="stop")
    create.return_value = NS(choices=[choice])
    chat = ChatModel(client, "test")
    assert await chat.plan("Q", []) == ["A", "B"]
    choice.message.content = "bad"
    assert await chat.plan("Q", ["A"]) == ["Q"]
    choice.message.content = DRAFT
    choice.finish_reason = "length"
    assert await chat.generate("Q", [response("A").results[0].chunk]) == ""
    messages = create.await_args.kwargs["messages"]
    assert "A is true." not in messages[0]["content"]
    assert json.loads(messages[1]["content"])["excerpts"] == [{"source": 1, "text": "A is true."}]


def test_limits() -> None:
    with pytest.raises(ValueError):
        Agent(AsyncMock(), AsyncMock(), NLIVerifier(Mock()), 3)
    with pytest.raises(ValueError):
        AgentSettings(
            postgres_password="a", neo4j_password="b", qdrant_api_key="c", max_query_retries=3
        )
    with pytest.raises(ValueError):
        NLIVerifier(Mock(), float("nan"))


@pytest.mark.asyncio
async def test_question_to_citation_with_http_transport() -> None:
    """No model downloads: real SDK, LangGraph, Qdrant search and SQL evidence lookup."""
    import os
    from uuid import uuid4

    import httpx
    from openai import AsyncOpenAI
    from qdrant_client import AsyncQdrantClient
    from sqlalchemy.ext.asyncio import create_async_engine

    from champsearch.indexing.models import TextVector
    from champsearch.indexing.vectors import VectorIndex
    from champsearch.ingest import ingest
    from champsearch.ingestion.pdf import Document, Page, point_id
    from champsearch.ingestion.store import Store
    from champsearch.retrieval import Options, Retriever
    from champsearch.retrieval.sources import VectorSearch

    replies = iter(
        [
            '{"queries":["first"]}',
            '{"claims":[{"sentence":"B is true.","source":1}]}',
            '{"queries":["second"]}',
            DRAFT,
        ]
    )
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["response_format"] == {"type": "json_object"}
        requests.append(json.loads(payload["messages"][1]["content"]))
        return httpx.Response(
            200,
            json={
                "id": "chat-test",
                "model": "test",
                "created": 1,
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": next(replies)},
                    }
                ],
            },
        )

    db = Store(create_async_engine(os.getenv("CHAMP_TEST_DB", "sqlite+aiosqlite://")))
    qdrant = AsyncQdrantClient(":memory:")
    encoder = Mock()
    encoder.text.return_value = [TextVector([1.0, 0.0], [2], [1.0])]
    encoder.image.return_value = [[1.0, 0.0]]
    encoder.dense_query.return_value = [1.0, 0.0]
    writer = VectorIndex(qdrant, encoder, "text", "visual", 2, 2)
    doc = Document(uuid4().hex, "test.pdf", (Page(1, "A is true.", [], b"image"),))
    try:
        await db.initialize()
        await writer.initialize()
        await ingest(doc, db, writer, AsyncMock())
        reader = VectorSearch(qdrant, encoder, "text", "visual")
        search = Retriever(
            db, {"dense": reader.dense}, lambda q, t: [1.0], Options(graph=0, bm25=0, visual=0)
        )
        async with AsyncOpenAI(
            base_url="https://chat.invalid/v1",
            api_key="test",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        ) as client:
            agent = Agent(
                ChatModel(client, "test"),
                search.search,
                NLIVerifier(lambda pairs: [float(a == b) for a, b in pairs]),
            )
            result = await agent.ask("Which is true?")
        assert result.answer == f"A is true. [{doc.id}:1]"
        assert result.claims[0].chunk_id == point_id(doc.id, 1, 0)
        assert requests[2]["previous_queries"] == ["first"]
        assert requests[3]["question"] == "Which is true?"
        assert len(requests) == 4 and result.attempts == 2
    finally:
        await db.engine.dispose()
        await qdrant.close()
