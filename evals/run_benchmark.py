"""Usage: python evals/run_benchmark.py data/golden.jsonl --output data/results.md"""

import argparse
import asyncio
import sys
from pathlib import Path

import structlog
from openai import AsyncOpenAI

from champsearch.agents.cli import AgentSettings
from champsearch.agents.llm import ChatModel
from champsearch.evaluation import Case, compare, load_cases, markdown
from champsearch.retrieval.cli import open_resources
from champsearch.verification.nli_verifier import DebertaScorer, NLIVerifier


async def run(cases: list[Case], cfg: AgentSettings, judge_model: str | None) -> str:
    async with (
        open_resources(cfg) as res,
        AsyncOpenAI(
            base_url=cfg.llm_base_url,
            api_key=cfg.llm_api_key.get_secret_value(),
            max_retries=0,
            timeout=120,
        ) as client,
    ):
        scorer = DebertaScorer(cfg.nli_model, cfg.model_device)
        judge = DebertaScorer(judge_model, cfg.model_device) if judge_model else scorer
        rows = await compare(
            cases,
            cfg,
            res,
            ChatModel(client, cfg.llm_model),
            NLIVerifier(scorer, cfg.nli_threshold),
            judge,
        )
        qualifier = (
            "Same model as verification; full scores are selection-biased."
            if judge.model_name == cfg.nli_model
            else "Separate evaluator."
        )
        return (
            f"Questions: {len(cases)} · Generator: {cfg.llm_model} · "
            f"NLI judge: {judge.model_name}\n\n{markdown(rows)}\n\n"
            f"Faithfulness is an entailment proxy. {qualifier}\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare ChampSearch pipelines on golden JSONL")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--judge-model", help="Optional independent NLI checkpoint")
    parser.add_argument("--validate-only", action="store_true", help="Check JSONL without services")
    args = parser.parse_args()
    structlog.configure(
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        processors=[structlog.processors.JSONRenderer()],
    )
    cases = load_cases(args.dataset)
    if args.validate_only:
        print(f"Validated {len(cases)} questions")
        return
    result = asyncio.run(run(cases, AgentSettings(), args.judge_model))
    if args.output:
        if args.output.resolve() == args.dataset.resolve():
            parser.error("Output must differ from the dataset")
        args.output.write_text(result, encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
