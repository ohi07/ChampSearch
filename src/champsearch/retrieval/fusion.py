"""Rank scores, not raw similarity values, are comparable across these stores."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Options(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False, extra="forbid")
    dense: float = Field(default=1, ge=0)
    bm25: float = Field(default=1, ge=0)
    visual: float = Field(default=1, ge=0)
    graph: float = Field(default=1, ge=0)
    k: int = Field(default=60, ge=0)
    candidates: int = Field(default=25, ge=1, le=100)
    contexts: int = Field(default=5, ge=1)
    timeout: float = Field(default=120, gt=0)

    @property
    def weights(self) -> dict[str, float]:
        return {"dense": self.dense, "bm25": self.bm25, "visual": self.visual, "graph": self.graph}

    @model_validator(mode="after")
    def valid(self) -> "Options":
        if not any(self.weights.values()) or self.contexts > self.candidates:
            raise ValueError("Enable a source and set contexts <= candidates")
        return self


@dataclass(frozen=True)
class Fused:
    chunk_id: str
    score: float
    ranks: dict[str, int]


def weighted_rrf(
    rankings: Mapping[str, Sequence[str]], weights: Mapping[str, float], k: int = 60
) -> list[Fused]:
    """Deduplicate each list before ranking. Stable chunk ID resolves exact ties."""
    if k < 0 or any(w < 0 or not isfinite(w) for w in weights.values()):
        raise ValueError("Invalid fusion settings")
    ranks: dict[str, dict[str, int]] = {}
    for name, ids in sorted(rankings.items()):
        if weights[name] == 0:
            continue
        for rank, cid in enumerate(dict.fromkeys(ids), start=1):
            ranks.setdefault(cid, {})[name] = rank
    results = [
        Fused(cid, sum(weights[name] / (k + rank) for name, rank in votes.items()), votes)
        for cid, votes in ranks.items()
    ]
    return sorted(results, key=lambda r: (-r.score, r.chunk_id))
