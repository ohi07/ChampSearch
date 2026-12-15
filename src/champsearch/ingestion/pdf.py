"""Run blocking PDF conversion outside the event loop."""

import asyncio
import hashlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

MAX_BYTES = 50 * 1024 * 1024
MAX_PAGES = 100


@dataclass(frozen=True)
class Page:
    number: int
    markdown: str
    tables: list[dict[str, Any]]
    png: bytes


@dataclass(frozen=True)
class Document:
    id: str
    filename: str
    pages: tuple[Page, ...]


def point_id(doc_id: str, page: int, ordinal: int | None = None) -> str:
    return str(uuid5(NAMESPACE_URL, f"champsearch:{doc_id}:{page}:{ordinal}"))


def chunks(markdown: str, limit: int = 1600) -> Iterator[str]:
    """Preserve paragraph/row boundaries when possible; never drop a long line."""
    if limit < 1:
        raise ValueError("limit must be positive")
    start = 0
    while start < len(markdown):
        end = start + limit
        if end < len(markdown):
            split = markdown.rfind("\n", start, end)
            if split >= start:
                end = split + 1
        text = markdown[start:end].strip()
        if text:
            yield text
        start = end


def _convert(data: bytes) -> Any:
    from docling.datamodel.base_models import ConversionStatus, InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling_core.types.io import DocumentStream

    options = PdfPipelineOptions(
        generate_page_images=True, images_scale=1.5, do_table_structure=True
    )
    converter = DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)},
    )
    result = converter.convert(
        DocumentStream(name="input.pdf", stream=BytesIO(data)),
        max_num_pages=MAX_PAGES,
        max_file_size=MAX_BYTES,
    )
    if result.status != ConversionStatus.SUCCESS:
        raise ValueError("Incomplete PDF conversion")
    return result.document


def _parse(path: Path, convert: Callable[[bytes], Any]) -> Document:
    if path.suffix.lower() != ".pdf" or not path.is_file():
        raise ValueError("Expected a local PDF file")
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES or not data.startswith(b"%PDF-"):
        raise ValueError("Invalid or oversized PDF")
    doc = convert(data)
    if not 1 <= len(doc.pages) <= MAX_PAGES:
        raise ValueError("Unexpected PDF page count")
    pages: list[Page] = []
    for number, page in sorted(doc.pages.items()):
        if number != len(pages) + 1 or page.image is None:
            raise ValueError("Missing page or page image")
        image = BytesIO()
        page.image.pil_image.convert("RGB").save(image, format="PNG")
        tables = [
            t.data.model_dump(mode="json")
            for t in doc.tables
            if any(p.page_no == number for p in t.prov)
        ]
        pages.append(Page(number, doc.export_to_markdown(page_no=number), tables, image.getvalue()))
    return Document(hashlib.sha256(data).hexdigest(), path.name, tuple(pages))


async def parse_pdf(path: Path, convert: Callable[[bytes], Any] = _convert) -> Document:
    return await asyncio.to_thread(_parse, path, convert)
