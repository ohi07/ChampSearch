"""One verified answer on stdout; diagnostics on stderr."""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict

import structlog
from openai import AsyncOpenAI
from pydantic import Field

from champsearch.retrieval.cli import SearchSettings, open_retriever
from champsearch.verification.nli_verifier import DEFAULT_MODEL, DebertaScorer, NLIVerifier

from .graph import Agent, Answer
from .llm import ChatModel


class AgentSettings(SearchSettings):
    nli_model: str = DEFAULT_MODEL
    nli_threshold: float = Field(default=0.75, gt=0, le=1)
    max_query_retries: int = Field(default=2, ge=0, le=2)


async def run(question: str, cfg: AgentSettings) -> Answer:
    async with (
        open_retriever(cfg) as retriever,
        AsyncOpenAI(
            base_url=cfg.llm_base_url,
            api_key=cfg.llm_api_key.get_secret_value(),
            timeout=120,
            max_retries=0,
        ) as client,
    ):
        verifier = NLIVerifier(DebertaScorer(cfg.nli_model, cfg.model_device), cfg.nli_threshold)
        agent = Agent(
            ChatModel(client, cfg.llm_model),
            retriever.search,
            verifier,
            cfg.max_query_retries,
            cfg.context_top_k,
        )
        return await agent.ask(question)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question against indexed text evidence")
    parser.add_argument("question")
    args = parser.parse_args()
    structlog.configure(
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.add_log_level,
            structlog.processors.JSONRenderer(),
        ],
    )
    try:
        response = asyncio.run(run(args.question, AgentSettings()))
    except Exception as exc:
        structlog.get_logger().error("answer_failed", error=type(exc).__name__)
        raise SystemExit(1) from None
    print(json.dumps(asdict(response), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
