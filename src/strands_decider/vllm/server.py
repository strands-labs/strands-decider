"""System One HTTP API on vLLM's continuous scheduler."""

from __future__ import annotations

import argparse
import asyncio
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.requests import ClientDisconnect
from vllm.exceptions import VLLMValidationError

from strands_decider.core.images import MAX_IMAGE_BYTES
from strands_decider.refusals import RequestRefused

from .. import __version__
from . import logger
from .decider import Decider
from .settings import Settings, settings

_LOOPBACK_HOSTS = ("127.0.0.1", "::1", "localhost")
_TEXT_BODY = 2**20
# Base64 inflates an image by 4/3; reserve that per image, plus room for the JSON around it.
_PER_IMAGE_BODY = MAX_IMAGE_BYTES * 4 // 3 + 1024
_BODY_TIMEOUT = 30.0


async def _body(request: Request, limit: int) -> bytes:
    declared = request.headers.get("content-length")
    try:
        size = int(declared) if declared is not None else None
    except ValueError:
        raise HTTPException(400, "invalid content-length") from None
    if size is not None and size > limit:
        raise HTTPException(413, f"request body exceeds {limit} bytes")
    data = bytearray()
    try:
        async with asyncio.timeout(_BODY_TIMEOUT):
            async for chunk in request.stream():
                data.extend(chunk)
                if len(data) > limit:
                    raise HTTPException(413, f"request body exceeds {limit} bytes")
    except TimeoutError:
        raise HTTPException(408, "request body timed out") from None
    return bytes(data)


def build_app(config: Settings, start_engine: Callable[[], Any]) -> FastAPI:
    body_limit = _TEXT_BODY + config.max_images * _PER_IMAGE_BODY
    inputs = ["text", "image"] if config.max_images > 0 else ["text"]

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        decider = app.state.decider = Decider(start_engine(), config)
        try:
            yield
        finally:
            decider.engine.shutdown()

    app = FastAPI(
        title="strands-decider serve-vllm",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    async def health(request: Request) -> dict[str, Any]:
        try:
            await request.app.state.decider.engine.check_health()
        except Exception as error:
            logger.error("strands-decider: engine unhealthy: %s", error)
            raise HTTPException(503, "engine unhealthy") from error
        return {
            "status": "ok",
            "model": config.served_name,
            "inputs": inputs,
            "max_length": config.max_length,
            "version": __version__,
        }

    async def systemone(request: Request) -> JSONResponse:
        started = time.perf_counter()
        decider: Decider = request.app.state.decider
        try:
            rendered = await decider.prepare(await _body(request, body_limit))
            response = await decider.answer(rendered)
        except HTTPException:
            raise
        except ClientDisconnect:
            return JSONResponse({"detail": "the client disconnected"}, status_code=400)
        except (RequestRefused, VLLMValidationError) as error:
            raise HTTPException(422, str(error)) from error
        except Exception:
            error_id = uuid.uuid4().hex[:16]
            logger.exception("strands-decider: request failed (error id %s)", error_id)
            return JSONResponse(
                {"detail": "internal server error", "error_id": error_id},
                status_code=500,
            )
        response["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return JSONResponse(response)

    for path in ("/health", "/ping"):
        app.add_api_route(path, health, methods=["GET"])
    for path in ("/v1/systemone", "/invocations"):
        app.add_api_route(path, systemone, methods=["POST"])
    return app


def serve(args: argparse.Namespace) -> None:
    import uvicorn
    from vllm.v1.engine.async_llm import AsyncLLM

    if args.host not in _LOOPBACK_HOSTS:
        logger.warning(
            "binding %s without authentication; put SageMaker IAM or an authenticating proxy "
            "in front of the server",
            args.host,
        )
    config = settings(args)
    uvicorn.run(
        build_app(config, lambda: AsyncLLM.from_engine_args(config.engine_args)),
        host=args.host,
        port=args.port,
        log_level="info",
        limit_concurrency=args.limit_concurrency,
    )
