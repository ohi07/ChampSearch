"""Fail-closed sentence extraction and entailment scoring."""

import asyncio
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from champsearch.retrieval.pipeline import Chunk, PageRef

DEFAULT_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
Pair = tuple[str, str]
Scorer = Callable[[list[Pair]], list[float]]


class Claim(BaseModel):
    """One sentence, one 1-based pointer into this attempt's evidence."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True, frozen=True)
    sentence: str = Field(min_length=1, max_length=600)
    source: int = Field(ge=1)

    @field_validator("sentence")
    @classmethod
    def single_sentence(cls, text: str) -> str:
        # Be conservative: decimal points are allowed, embedded sentence endings are not.
        if (
            not any(c.isalnum() for c in text)
            or not text.endswith(".")
            or re.search(r"[\[\]\r\n;!?。\uff01\uff1f]|(?<!\d)\.|\.(?!\d)", text[:-1])
        ):
            raise ValueError("Expected one sentence without embedded citations")
        return text


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    claims: list[Claim] = Field(max_length=10)


def extract_claims(raw: str) -> list[Claim]:
    """Reject the whole draft rather than silently dropping an uncited fragment."""
    if len(raw) > 16000:
        return []
    try:
        return Draft.model_validate_json(raw).claims
    except ValidationError:
        return []


@dataclass(frozen=True)
class VerifiedClaim:
    sentence: str
    source: PageRef
    chunk_id: str
    entailment: float

    @property
    def cited(self) -> str:
        return f"{self.sentence} [{self.source.doc_id}:{self.source.page}]"


def entailment_index(labels: Mapping[int, str]) -> int:
    matches = [int(i) for i, label in labels.items() if label.strip().casefold() == "entailment"]
    if len(matches) != 1 or not 0 <= matches[0] < len(labels):
        raise ValueError("Missing or ambiguous entailment class")
    return matches[0]


class DebertaScorer:
    """Lazy CPU/GPU inference. Never silently truncate a claim or its premise."""

    def __init__(self, model: str = DEFAULT_MODEL, device: str = "auto") -> None:
        self.model_name = model
        self.device = device

    @cached_property
    def backend(self) -> tuple[Any, Any, int]:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = self.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        index = entailment_index(model.config.id2label)
        return tokenizer, model.to(device).eval(), index

    def __call__(self, pairs: list[Pair]) -> list[float]:
        import torch

        tokenizer, model, index = self.backend
        limit = min(tokenizer.model_max_length, model.config.max_position_embeddings)
        scores: list[float] = []
        with torch.inference_mode():
            for premise, hypothesis in pairs:
                batch = tokenizer(premise, hypothesis, truncation=False, return_tensors="pt")
                if batch["input_ids"].shape[1] > limit:
                    scores.append(0.0)
                    continue
                logits = model(**batch.to(model.device)).logits
                probability = torch.softmax(logits.float(), dim=-1)[0, index]
                scores.append(float(probability.item()))
        return scores


class NLIVerifier:
    def __init__(self, score: Scorer, threshold: float = 0.75) -> None:
        if not 0 < threshold <= 1:
            raise ValueError("Threshold must be in (0, 1]")
        self.score = score
        self.threshold = threshold

    async def verify(self, raw: str, chunks: Sequence[Chunk]) -> tuple[VerifiedClaim, ...]:
        claims = extract_claims(raw)
        if not claims or any(c.source > len(chunks) for c in claims):
            return ()
        evidence = [chunks[c.source - 1] for c in claims]
        if any(not chunk.text.strip() for chunk in evidence):
            return ()
        pairs = [(chunk.text, c.sentence) for c, chunk in zip(claims, evidence, strict=True)]
        scores = await asyncio.to_thread(self.score, pairs)
        if len(scores) != len(pairs) or any(
            not math.isfinite(s) or not 0 <= s <= 1 for s in scores
        ):
            raise ValueError("Invalid NLI scores")
        if any(s < self.threshold for s in scores):
            return ()
        return tuple(
            VerifiedClaim(c.sentence, chunk.source, chunk.chunk_id, s)
            for c, chunk, s in zip(claims, evidence, scores, strict=True)
        )
