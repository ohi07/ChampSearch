"""Query-side adapters for the Phase 2 models, loaded only on first use."""

from functools import cached_property
from typing import Any, cast

from champsearch.indexing.models import Encoders


class QueryModels(Encoders):
    def __init__(self, dense: str, visual: str, reranker: str, device: str = "auto") -> None:
        super().__init__(dense, visual, device)
        self.reranker_name = reranker

    def dense_query(self, query: str) -> list[float]:
        vector = self.dense.encode([query], normalize_embeddings=True, show_progress_bar=False)
        return cast(list[float], vector[0].tolist())

    def sparse_query(self, query: str) -> tuple[list[int], list[float]]:
        # Document term frequencies must not be applied a second time on queries.
        vector = next(iter(self.sparse.query_embed(query)))
        return vector.indices.tolist(), vector.values.tolist()

    def visual_query(self, query: str) -> list[list[float]]:
        import torch

        model, processor = self.colpali
        with torch.inference_mode():
            batch = processor.process_queries([query]).to(self.device)
            return cast(list[list[float]], model(**batch)[0].float().cpu().tolist())

    @cached_property
    def reranker(self) -> Any:
        from sentence_transformers import CrossEncoder

        return CrossEncoder(self.reranker_name, device=self.device, max_length=512)

    def score(self, query: str, texts: list[str]) -> list[float]:
        scores = self.reranker.predict(
            [(query, t) for t in texts], batch_size=8, show_progress_bar=False
        )
        return [float(s) for s in scores]
