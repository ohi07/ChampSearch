# Reproduce the three-way comparison

Run from the repository root with `python -m pip install -e ".[dev,ml]"`, a configured
`.env`, the database stack and a JSON-capable LLM. Start with a clean test corpus;
unrelated documents change the rankings. No live measurements are checked in.

```bash
python evals/make_sample.py data/sample
python evals/run_benchmark.py data/sample/golden.jsonl --validate-only
champsearch-ingest data/sample/sites.pdf
python evals/run_benchmark.py data/sample/golden.jsonl --output data/sample/results.md
```

The first two commands need only the development dependencies. The generator creates
six fictional pages and seven questions, including a two-page comparison. This checks
wiring, not real-world quality. Use a new output directory each time.

## Golden JSONL

For your own PDFs, use one unique question and one or more relevant pages per line.
Use each actual PDF's lowercase SHA-256 as `doc_id` and one-based page numbers.
Illustrative row (replace the placeholder hash):

```json
{"question":"Which site manages Orchid?","relevant":[{"doc_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","page":1}]}
```

The runner rejects malformed or duplicate labels, missing or unready gold pages,
disabled full-pipeline branches and degraded searches. Keep `CONTEXT_TOP_K=5`.
Use the same index, prompts, generator and hardware for comparisons. Record model
revisions, environment settings without secrets and corpus hashes alongside results.

## Interpretation

- **Dense:** BGE-M3 only, preserving dense rank. **Hybrid:** dense + BM25, weighted
  RRF and cross-encoder. Both use one generation attempt without an NLI gate.
- **Full:** LangGraph decomposition, all four rankings, reranking and bounded NLI
  retries. Its evidence is the final round's context, not a union of earlier rounds.
  This is an end-to-end comparison, not an isolated test of a single component.
- **Recall@5:** fraction of distinct relevant pages found in the first five chunks.
  Duplicate pages occupy rank slots but count only once toward recall.
- **MRR@5:** reciprocal rank of the first relevant chunk, or zero if absent.
- **Citation precision:** fraction of cited claims pointing to a gold page. This
  tests page relevance, not whether the question was fully answered.
- **Faithfulness:** mean NLI entailment probability for each sentence against its
  selected chunk. The default judge shares the verifier, creating selection bias for
  the full pipeline. Use `--judge-model NAME` for a different compatible classifier
  with an explicit entailment label. This is a proxy, not a human factuality score.
- **Coverage:** fraction of questions with at least one well-formed cited claim.
  A missing, malformed or abstained answer gets zero coverage, citation precision
  and faithfulness. Retrieval metrics still count. All columns average over questions.
