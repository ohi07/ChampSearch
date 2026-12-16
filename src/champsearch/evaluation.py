"""Page-level retrieval metrics and claim-level scores for three ablations."""

import asyncio
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from sqlalchemy import select

from champsearch.agents.cli import AgentSettings
from champsearch.agents.graph import Agent, LanguageModel
from champsearch.ingestion.store import Parent, Source, Store
from champsearch.retrieval.cli import Resources
from champsearch.retrieval.pipeline import Result, Retriever
from champsearch.verification.nli_verifier import NLIVerifier, Scorer, extract_claims

PageKey = tuple[str, int]
MODES = ("Naive Dense RAG", "Hybrid + Rerank", "ChampSearch (Full + NLI)")


class GoldPage(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    doc_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    page: int = Field(ge=1)


class Case(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=4096)
    relevant: list[GoldPage] = Field(min_length=1)

    @property
    def pages(self) -> set[PageKey]:
        return {(p.doc_id, p.page) for p in self.relevant}

    @field_validator("relevant")
    @classmethod
    def unique(cls, items: list[GoldPage]) -> list[GoldPage]:
        if len({(p.doc_id, p.page) for p in items}) != len(items):
            raise ValueError("Duplicate golden page")
        return items


def load_cases(path: Path) -> list[Case]:
    seen: set[str] = set()
    cases = []
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                case = Case.model_validate_json(line)
            except ValidationError as exc:
                raise ValueError(f"Invalid golden row {i}") from exc
            if case.question in seen:
                raise ValueError(f"Duplicate question at row {i}")
            seen.add(case.question)
            cases.append(case)
    if not cases:
        raise ValueError("No golden questions")
    return cases


async def validate_corpus(store: Store, cases: list[Case]) -> None:
    expected = {key for case in cases for key in case.pages}
    stmt = (
        select(Parent.doc_id, Parent.number)
        .join(Source, Parent.doc_id == Source.id)
        .where(Source.status == "ready", Parent.doc_id.in_({doc for doc, _ in expected}))
    )
    async with store.sessions() as session:
        present = {(d, n) for d, n in await session.execute(stmt)}
    if missing := expected - present:
        raise ValueError(f"{len(missing)} golden pages missing or not ready")


@dataclass(frozen=True)
class Metrics:
    recall: float
    reciprocal_rank: float
    precision: float
    faithfulness: float
    coverage: float


def measure(
    gold: set[PageKey], retrieved: list[PageKey], citations: list[PageKey], entailment: list[float]
) -> Metrics:
    if (
        not gold
        or len(citations) != len(entailment)
        or any(not math.isfinite(s) or not 0 <= s <= 1 for s in entailment)
    ):
        raise ValueError("Invalid metric inputs")
    ranked = retrieved[:5]
    recall = len(set(ranked) & gold) / len(gold)
    rr = next((1 / i for i, key in enumerate(ranked, 1) if key in gold), 0.0)
    precision = sum(key in gold for key in citations) / len(citations) if citations else 0.0
    return Metrics(
        recall, rr, precision, fmean(entailment) if entailment else 0.0, float(bool(citations))
    )


def markdown(rows: dict[str, list[Metrics]]) -> str:
    table = [
        "| Pipeline | Recall@5 | MRR@5 | Citation Precision | Faithfulness | Coverage |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, samples in rows.items():
        values = [
            fmean(getattr(m, field) for m in samples) for field in Metrics.__dataclass_fields__
        ]
        table.append(f"| {name} | " + " | ".join(f"{value:.4f}" for value in values) + " |")
    return "\n".join(table)


async def _grade(
    case: Case, results: list[Result], claims: list[tuple[str, str]], judge: Scorer
) -> Metrics:
    chunks = {r.chunk.chunk_id: r.chunk for r in results}
    ranked = [(r.chunk.source.doc_id, r.chunk.source.page) for r in results]
    cited = [(chunks[cid].source.doc_id, chunks[cid].source.page) for _, cid in claims]
    pairs = [(chunks[cid].text, sentence) for sentence, cid in claims]
    scores = await asyncio.to_thread(judge, pairs) if pairs else []
    return measure(case.pages, ranked, cited, scores)


async def baseline(
    case: Case, retriever: Retriever, model: LanguageModel, judge: Scorer
) -> Metrics:
    response = await retriever.search(case.question)
    if response.unavailable:
        raise RuntimeError("Degraded baseline retrieval; benchmark stopped")
    chunks = [r.chunk for r in response.results]
    raw = await model.generate(case.question, chunks) if chunks else ""
    draft = extract_claims(raw)
    # Same answer format, but no NLI gate, decomposition or rewriting for baselines.
    claims = (
        [(c.sentence, chunks[c.source - 1].chunk_id) for c in draft]
        if all(c.source <= len(chunks) for c in draft)
        else []
    )
    return await _grade(case, response.results, claims, judge)


async def compare(
    cases: list[Case],
    cfg: AgentSettings,
    res: Resources,
    model: LanguageModel,
    verifier: NLIVerifier,
    judge: Scorer,
) -> dict[str, list[Metrics]]:
    options = cfg.options()
    if options.contexts != 5 or not all(options.weights.values()):
        raise ValueError("Benchmark requires CONTEXT_TOP_K=5 and all weights positive")
    await validate_corpus(res.store, cases)
    dense = res.retriever(
        options.model_copy(update={"bm25": 0, "graph": 0, "visual": 0}), rerank=False
    )
    hybrid = res.retriever(options.model_copy(update={"graph": 0, "visual": 0}))
    agent = Agent(model, res.retriever(options).search, verifier, cfg.max_query_retries, 5)
    rows: dict[str, list[Metrics]] = {mode: [] for mode in MODES}
    for case in cases:
        rows[MODES[0]].append(await baseline(case, dense, model, judge))
        rows[MODES[1]].append(await baseline(case, hybrid, model, judge))
        answer, evidence = await agent.ask_with_evidence(case.question)
        if answer.unavailable:
            raise RuntimeError("Degraded full retrieval; benchmark stopped")
        claims = [(c.sentence, c.chunk_id) for c in answer.claims]
        rows[MODES[2]].append(await _grade(case, evidence, claims, judge))
    return rows
