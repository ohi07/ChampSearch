"""Lazy optional model dependencies; invoke these synchronous methods in a worker."""

from functools import cached_property
from io import BytesIO
from typing import Any, NamedTuple, cast


class TextVector(NamedTuple):
    dense: list[float]
    indices: list[int]
    values: list[float]


class Encoders:
    def __init__(self, dense: str, visual: str, device: str = "auto") -> None:
        self.dense_name = dense
        self.visual_name = visual
        self.requested = device

    @cached_property
    def device(self) -> str:
        import torch

        if self.requested != "auto":
            return self.requested
        return "cuda" if torch.cuda.is_available() else "cpu"

    @cached_property
    def dense(self) -> Any:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.dense_name, device=self.device)

    @cached_property
    def sparse(self) -> Any:
        from fastembed import SparseTextEmbedding

        return SparseTextEmbedding(model_name="Qdrant/bm25")

    def text(self, texts: list[str]) -> list[TextVector]:
        dense = self.dense.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        sparse = self.sparse.embed(texts)
        return [
            TextVector(d.tolist(), s.indices.tolist(), s.values.tolist())
            for d, s in zip(dense, sparse, strict=True)
        ]

    @cached_property
    def colpali(self) -> tuple[Any, Any]:
        import torch
        from colpali_engine.models import ColPali, ColPaliProcessor

        dtype = torch.float32
        if self.device.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model = ColPali.from_pretrained(self.visual_name, torch_dtype=dtype)
        return model.to(self.device).eval(), ColPaliProcessor.from_pretrained(self.visual_name)

    def image(self, png: bytes) -> list[list[float]]:
        import torch
        from PIL import Image

        model, processor = self.colpali
        with Image.open(BytesIO(png)) as image, torch.inference_mode():
            inputs = processor.process_images([image.convert("RGB")]).to(self.device)
            vectors = model(**inputs)[0].float().cpu().tolist()
            return cast(list[list[float]], vectors)
