import json
from unittest.mock import MagicMock, Mock, patch

import pytest

from champsearch.retrieval.pipeline import Chunk, PageRef
from champsearch.verification.nli_verifier import (
    DebertaScorer,
    NLIVerifier,
    entailment_index,
    extract_claims,
)

PAGE = PageRef("abc", "report.pdf", "p", 2)
CHUNKS = [Chunk(PAGE, "c1", "Revenue was 10."), Chunk(PAGE, "c2", "Profit was 1.5.")]
RAW = json.dumps(
    {
        "claims": [
            {"sentence": "Profit was 1.5.", "source": 2},
            {"sentence": "Revenue was 10.", "source": 1},
        ]
    }
)


@pytest.mark.asyncio
async def test_exact_chunk_and_inclusive_threshold() -> None:
    score = Mock(return_value=[0.75, 0.99])
    result = await NLIVerifier(score).verify(RAW, CHUNKS)
    score.assert_called_once_with(
        [("Profit was 1.5.", "Profit was 1.5."), ("Revenue was 10.", "Revenue was 10.")]
    )
    assert [c.chunk_id for c in result] == ["c2", "c1"]
    assert result[0].cited == "Profit was 1.5. [abc:2]"
    score.return_value = [0.99, 0.749]
    assert await NLIVerifier(score).verify(RAW, CHUNKS) == ()


@pytest.mark.parametrize(
    "raw",
    [
        "unstructured text",
        '{"claims":[]}',
        RAW + " more text",
        '{"claims":[{"sentence":"One. Two.","source":1}]}',
        '{"claims":[{"sentence":"One [fake:3].","source":1}]}',
        '{"claims":[{"sentence":"One.","source":true}]}',
        '{"claims":[{"sentence":"One.","source":0}]}',
        '{"claims":[{"sentence":"One.","source":1},{"sentence":"Missing."}]}',
        '{"claims":[{"sentence":"One.","source":1}],"other":"unsupported"}',
    ],
)
def test_malformed_drafts(raw: str) -> None:
    assert extract_claims(raw) == []


@pytest.mark.asyncio
async def test_out_of_range_and_blank_evidence() -> None:
    score = Mock()
    verifier = NLIVerifier(score)
    assert not await verifier.verify(RAW, CHUNKS[:1])
    assert not await verifier.verify(RAW, [*CHUNKS[:1], Chunk(PAGE, "b", "  ")])
    score.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("scores", [[1.0], [0.8, float("nan")], [1.1, 0.9]])
async def test_invalid_output_is_an_error(scores: list[float]) -> None:
    with pytest.raises(ValueError, match="Invalid NLI"):
        await NLIVerifier(lambda pairs: scores).verify(RAW, CHUNKS)


def test_labels_and_lengths() -> None:
    assert entailment_index({0: "neutral", 1: "Entailment", 2: "contradiction"}) == 1
    with pytest.raises(ValueError):
        entailment_index({0: "LABEL_0"})
    tokenizer = MagicMock(model_max_length=512)
    model = MagicMock()
    model.config.max_position_embeddings = 512
    normal, too_long = MagicMock(), MagicMock()
    normal["input_ids"].shape = (1, 512)
    too_long["input_ids"].shape = (1, 513)
    normal.to.return_value = {"input_ids": "x"}
    tokenizer.side_effect = [normal, too_long]
    torch = MagicMock()
    torch.softmax.return_value[0, 1].item.return_value = 0.83
    scorer = DebertaScorer()
    scorer.__dict__["backend"] = (tokenizer, model, 1)
    with patch.dict("sys.modules", {"torch": torch}):
        assert scorer([("context", "claim"), ("long", "claim")]) == [0.83, 0.0]
    model.assert_called_once_with(input_ids="x")
    tokenizer.assert_any_call("context", "claim", truncation=False, return_tensors="pt")
    torch.softmax.return_value.__getitem__.assert_called_with((0, 1))
