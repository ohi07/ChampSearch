"""Negotiate compression only for complete, non-streaming textual responses."""

import asyncio
import gzip

import brotli
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

TYPES = {"text/html", "text/css", "text/javascript", "application/javascript", "application/json"}


def encoding(header: str) -> str | None:
    weights: dict[str, float] = {}
    for item in header.lower().split(","):
        name, *params = item.strip().split(";")
        weight = 1.0
        for param in params:
            k, _, value = param.partition("=")
            if k.strip() == "q":
                try:
                    weight = float(value)
                except ValueError:
                    weight = 0
        weights[name.strip()] = weight if 0 <= weight <= 1 else 0
    br, gz = (weights.get(k, weights.get("*", 0)) for k in ("br", "gzip"))
    if max(br, gz) <= 0 or max(br, gz) < weights.get("identity", 0):
        return None
    return "br" if br >= gz else "gzip"


def compress(data: bytes, method: str) -> bytes:
    if method == "br":
        return bytes(brotli.compress(data, quality=4))
    return gzip.compress(data, compresslevel=5)


class Compression:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] == "HEAD":
            await self.app(scope, receive, send)
            return
        start: Message | None = None

        async def emit(message: Message) -> None:
            nonlocal start
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                media = headers.get("content-type", "").split(";")[0]
                if (
                    message["status"] == 200
                    and media in TYPES
                    and "content-encoding" not in headers
                    and "content-range" not in headers
                    and "no-transform" not in headers.get("cache-control", "").lower()
                ):
                    headers.add_vary_header("Accept-Encoding")
                    start = message
                    return
            elif start is not None:
                body = message.get("body", b"")
                if (
                    message["type"] == "http.response.body"
                    and not message.get("more_body")
                    and len(body) >= 512
                ):
                    method = encoding(Headers(scope=scope).get("accept-encoding", ""))
                    if method:
                        packed = await asyncio.to_thread(compress, body, method)
                        if len(packed) < len(body):
                            message["body"] = packed
                            headers = MutableHeaders(scope=start)
                            headers["Content-Encoding"] = method
                            headers["Content-Length"] = str(len(packed))
                            if "etag" in headers and not headers["etag"].startswith("W/"):
                                headers["ETag"] = "W/" + headers["etag"]
                await send(start)
                start = None
            await send(message)

        await self.app(scope, receive, emit)
