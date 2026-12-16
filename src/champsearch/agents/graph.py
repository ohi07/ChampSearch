"""Bounded LangGraph workflow. Only verified evidence exits the public interface."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal, Protocol, TypedDict

import structlog
from langgraph.graph import END, START, StateGraph

from champsearch.retrieval.pipeline import Chunk, Response, Result
from champsearch.verification.nli_verifier import NLIVerifier, VerifiedClaim

log = structlog.get_logger()


class LanguageModel(Protocol):
    async def plan(self, question: str, previous: list[str]) -> list[str]: ...
    async def generate(self, question: str, chunks: list[Chunk]) -> str: ...


class State(TypedDict, total=False):
    question: str
    queries: list[str]
    evidence: list[Result]
    draft: str
    claims: tuple[VerifiedClaim, ...]
    retries: int
    unavailable: list[str]


@dataclass(frozen=True)
class Answer:
    status: Literal["verified", "abstained"]
    answer: str
    claims: tuple[VerifiedClaim, ...]
    attempts: int
    unavailable: list[str]


class Agent:
    def __init__(
        self,
        model: LanguageModel,
        search: Callable[[str], Awaitable[Response]],
        verifier: NLIVerifier,
        max_retries: int = 2,
        context_limit: int = 5,
    ) -> None:
        if max_retries not in (0, 1, 2) or not 1 <= context_limit <= 100:
            raise ValueError("Invalid retry or context limit")
        self.model = model
        self.search = search
        self.verifier = verifier
        self.max_retries = max_retries
        self.context_limit = context_limit
        builder = StateGraph(State)
        builder.add_node("decompose", self._plan)
        builder.add_node("retrieve", self._retrieve)
        builder.add_node("generate", self._generate)
        builder.add_node("verify", self._verify)
        builder.add_node("rewrite", self._plan)
        builder.add_edge(START, "decompose")
        builder.add_edge("decompose", "retrieve")
        builder.add_edge("retrieve", "generate")
        builder.add_edge("generate", "verify")
        builder.add_conditional_edges("verify", self._route, {"stop": END, "retry": "rewrite"})
        builder.add_edge("rewrite", "retrieve")
        self._workflow = builder.compile()

    async def _plan(self, state: State) -> State:
        previous = state.get("queries", [])
        queries = await self.model.plan(state["question"], previous)
        return {
            "queries": queries,
            "retries": state.get("retries", -1) + 1,
            "draft": "",
            "evidence": [],
            "claims": (),
        }

    async def _retrieve(self, state: State) -> State:
        # Keep model access serial across subqueries; each search already fans out.
        responses = [await self.search(q) for q in state["queries"]]
        unavailable = set(state.get("unavailable", []))
        for response in responses:
            unavailable.update(response.unavailable)
        # Interleave by rank so one subquestion cannot monopolize the budget.
        selected: dict[str, Result] = {}
        for rank in range(max((len(r.results) for r in responses), default=0)):
            for response in responses:
                if rank < len(response.results):
                    result = response.results[rank]
                    selected.setdefault(result.chunk.chunk_id, result)
        return {
            "evidence": list(selected.values())[: self.context_limit],
            "unavailable": sorted(unavailable),
        }

    async def _generate(self, state: State) -> State:
        if not state["evidence"]:
            return {"draft": ""}
        return {
            "draft": await self.model.generate(
                state["question"], [r.chunk for r in state["evidence"]]
            )
        }

    async def _verify(self, state: State) -> State:
        claims = await self.verifier.verify(state["draft"], [r.chunk for r in state["evidence"]])
        await log.ainfo(
            "verification",
            attempt=state["retries"] + 1,
            passed=bool(claims),
            evidence_count=len(state["evidence"]),
        )
        return {"draft": "", "claims": claims}

    def _route(self, state: State) -> Literal["stop", "retry"]:
        return "stop" if state["claims"] or state["retries"] >= self.max_retries else "retry"

    async def ask(self, question: str) -> Answer:
        answer, _ = await self.ask_with_evidence(question)
        return answer

    async def ask_with_evidence(self, question: str) -> tuple[Answer, list[Result]]:
        """Internal evidence for evaluation and path lookup; never return raw drafts."""
        if not question.strip():
            raise ValueError("Empty question")
        state = await self._workflow.ainvoke({"question": question.strip()})
        claims: tuple[VerifiedClaim, ...] = state["claims"]
        answer = " ".join(c.cited for c in claims) if claims else "Insufficient verified evidence."
        return Answer(
            "verified" if claims else "abstained",
            answer,
            claims,
            state["retries"] + 1,
            state["unavailable"],
        ), state["evidence"]
