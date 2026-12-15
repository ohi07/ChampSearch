from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from PIL import Image

from champsearch.ingestion.pdf import chunks, parse_pdf, point_id


@pytest.mark.asyncio
async def test_page_image_table_and_hash(tmp_path: Path) -> None:
    path = tmp_path / "a.pdf"
    path.write_bytes(b"%PDF-test")
    page = NS(image=NS(pil_image=Image.new("RGB", (3, 4))))
    table = NS(prov=[NS(page_no=2)], data=Mock())
    table.data.model_dump.return_value = {"rows": 1}
    conversion = NS(
        pages={2: page, 1: page},
        tables=[table],
        export_to_markdown=lambda page_no: f"Page {page_no}",
    )
    convert = Mock(return_value=conversion)
    doc = await parse_pdf(path, convert)
    copy = await parse_pdf(path.rename(tmp_path / "b.pdf"), convert)
    assert doc.id == copy.id
    assert [p.markdown for p in doc.pages] == ["Page 1", "Page 2"]
    assert doc.pages[0].tables == [] and doc.pages[1].tables == [{"rows": 1}]
    assert doc.pages[0].png.startswith(b"\x89PNG")
    conversion.pages[1].image = None
    with pytest.raises(ValueError, match="Missing"):
        await parse_pdf(tmp_path / "b.pdf", convert)


@pytest.mark.asyncio
async def test_reject_invalid_pdf(tmp_path: Path) -> None:
    path = tmp_path / "invalid.pdf"
    path.write_bytes(b"not a PDF")
    convert = Mock()
    with pytest.raises(ValueError, match="Invalid"):
        await parse_pdf(path, convert)
    convert.assert_not_called()


def test_boundaries() -> None:
    assert list(chunks("abc\ndefghijk", 5)) == ["abc", "defgh", "ijk"]
    assert not list(chunks("  "))
    with pytest.raises(ValueError):
        list(chunks("a", 0))
    assert len({point_id("a", 1), point_id("a", 1, 0), point_id("a", 2, 0)}) == 3
