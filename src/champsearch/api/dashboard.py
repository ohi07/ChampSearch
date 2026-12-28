"""Public shell only. No data or API credentials are embedded in these files."""

from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException, Response

router = APIRouter(include_in_schema=False)
ROOT = Path(__file__).parent.parent / "web"
ASSETS = {"app.js", "art.js", "style.css"}


@lru_cache(maxsize=4)
def asset(name: str) -> bytes:
    return (ROOT / name).read_bytes()


@router.get("/")
def dashboard() -> Response:
    return Response(
        asset("index.html"),
        media_type="text/html",
        headers={
            "Content-Security-Policy": (
                "default-src 'self'; img-src 'self' blob:; base-uri 'none'; "
                "frame-ancestors 'none'; object-src 'none'; form-action 'self'"
            ),
            "Referrer-Policy": "no-referrer",
            "Cache-Control": "no-cache",
        },
    )


@router.get("/assets/{name}")
def static_asset(name: str) -> Response:
    if name not in ASSETS:
        raise HTTPException(404)
    return Response(
        asset(name),
        media_type="text/css" if name.endswith(".css") else "text/javascript",
        headers={"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"},
    )
