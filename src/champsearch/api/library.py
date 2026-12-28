"""Read-only, ready-document browser. The API key alone does not enable browsing."""

import asyncio
from collections import OrderedDict
from io import BytesIO
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response
from PIL import Image
from pydantic import BaseModel
from sqlalchemy import func, select

from champsearch.ingestion.store import Parent, Source, Store

router = APIRouter()
SHA = r"^[a-f0-9]{64}$"
WIDTH = {"small": 320, "medium": 720, "large": 1440}
BUDGET = 16 * 1024 * 1024


class Item(BaseModel):
    id: str
    filename: str
    pages: int


class Documents(BaseModel):
    items: list[Item]
    next_cursor: str | None


def library(request: Request) -> Store:
    if not request.app.state.library:
        raise HTTPException(403, "Document browsing disabled")
    store: Store = request.app.state.runtime.resources.store
    return store


@router.get("/session")
async def session(request: Request, response: Response) -> dict[str, bool]:
    response.headers["Cache-Control"] = "private, no-store"
    return {"library": request.app.state.library}


@router.get("/documents")
async def documents(
    store: Annotated[Store, Depends(library)],
    response: Response,
    q: Annotated[str, Query(max_length=160)] = "",
    after: Annotated[str | None, Query(pattern=SHA)] = None,
    limit: Annotated[int, Query(ge=1, le=48)] = 12,
) -> Documents:
    response.headers["Cache-Control"] = "private, no-store"
    ready = select(Source.id, Source.filename).where(Source.status == "ready")
    if after:
        ready = ready.where(Source.id > after)
    if q.strip():
        ready = ready.where(Source.filename.icontains(q.strip(), autoescape=True))
    # Limit before aggregation. Never load page images to count pages.
    window = ready.order_by(Source.id).limit(limit + 1).subquery()
    stmt = (
        select(window.c.id, window.c.filename, func.count(Parent.id))
        .outerjoin(Parent, Parent.doc_id == window.c.id)
        .group_by(window.c.id, window.c.filename)
        .order_by(window.c.id)
    )
    async with store.sessions() as db:
        rows = (await db.execute(stmt)).all()
    items = [Item(id=i, filename=f, pages=n) for i, f, n in rows[:limit]]
    return Documents(items=items, next_cursor=items[-1].id if len(rows) > limit else None)


def thumbnail(png: bytes, width: int) -> bytes:
    with Image.open(BytesIO(png), formats=["PNG"]) as image:
        image.thumbnail((width, width * 2), Image.Resampling.LANCZOS)
        out = BytesIO()
        image.save(out, format="WEBP", quality=85, method=3)
        return out.getvalue()


class Previews:
    """Per-app, byte-bounded LRU for immutable ready pages. No PNG retention."""

    def __init__(self) -> None:
        self.data: OrderedDict[tuple[str, int, int], bytes] = OrderedDict()
        self.total = 0
        self.slots = asyncio.Semaphore(2)

    async def get(self, store: Store, doc: str, page: int, width: int) -> bytes:
        key = (doc, page, width)
        async with self.slots:
            if key in self.data:
                self.data.move_to_end(key)
                return self.data[key]
            stmt = (
                select(Parent.png)
                .join(Source)
                .where(Source.id == doc, Source.status == "ready", Parent.number == page)
            )
            async with store.sessions() as db:
                png = await db.scalar(stmt)
            if png is None:
                raise HTTPException(404, "Page not found")
            data = await asyncio.to_thread(thumbnail, png, width)
            if key not in self.data and len(data) <= BUDGET:
                while self.total + len(data) > BUDGET:
                    self.total -= len(self.data.popitem(last=False)[1])
                self.data[key] = data
                self.total += len(data)
            return data


@router.get(
    "/documents/{doc_id}/pages/{page}/preview",
    response_class=Response,
    responses={200: {"content": {"image/webp": {}}}},
)
async def preview(
    request: Request,
    store: Annotated[Store, Depends(library)],
    doc_id: Annotated[str, Path(pattern=SHA)],
    page: Annotated[int, Path(ge=1, le=100)],
    size: Literal["small", "medium", "large"] = "small",
) -> Response:
    previews: Previews = request.app.state.previews
    data = await previews.get(store, doc_id, page, WIDTH[size])
    return Response(data, media_type="image/webp", headers={"Cache-Control": "private, no-store"})
