"""The System One API of the image's model checkpoint, as an AWS Lambda function (README.md).

A Function URL request gets GET /health and POST /v1/systemone. A direct invocation passes a System
One request as the event and gets the response back. model.py loads the checkpoint into llama.cpp as
the DecisionEngine `serve` answers with, and the routes answer as `serve`'s do for a model checkpoint.

An invalid request, an image that can't be read, or a request over a limit is the request's fault
(a pydantic ValidationError, or a RequestRefused), each refused before any token runs. Through the
Function URL it gets a 422, and any other failure while answering a 500; a direct invocation raises
it, and Lambda reports a function error. A failed model load fails the invocation, which a Function
URL returns as a 502.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import model
from pydantic import ValidationError

from strands_decider.core import Request
from strands_decider.decision import DecisionEngine
from strands_decider.refusals import RequestRefused

_log = logging.getLogger("decider")
_log.setLevel(logging.INFO)

_MODEL_DIR = os.environ.get("DECIDER_MODEL_DIR", "/opt/model")  # the Dockerfile's, unless set
_ROUTES = {"/health": "GET", "/v1/systemone": "POST"}
# The most tokens a request may forward, the state once plus every question, unless
# DECIDER_MAX_REQUEST_TOKENS sets it (0: no limit). It keeps the slowest request measured within
# the function's timeout (README.md, Limits).
_DEFAULT_MAX_REQUEST_TOKENS = 16384


def _load() -> DecisionEngine:
    raw = os.environ.get("DECIDER_MAX_REQUEST_TOKENS", "")
    limit = int(raw) if raw else _DEFAULT_MAX_REQUEST_TOKENS
    if limit < 0:  # checked before the model loads, so a misconfiguration fails at once
        raise ValueError(f"DECIDER_MAX_REQUEST_TOKENS must be 0 (no limit) or more, not {limit}")
    return model.load(_MODEL_DIR, limit or None)


def _exit_if_failed(future: Future) -> None:
    # Every invocation would fail; exit, and Lambda replaces the environment.
    if future.exception() is not None:
        _log.error("model load failed", exc_info=future.exception())
        os._exit(1)


# On demand, the model loads in a background thread: Lambda gives an on-demand init 10 s, and every
# invocation waits for the load. With provisioned concurrency it loads at import.
if os.environ.get("AWS_LAMBDA_INITIALIZATION_TYPE") == "on-demand":
    _model: Future = ThreadPoolExecutor(max_workers=1).submit(_load)
    _model.add_done_callback(_exit_if_failed)
else:
    _model = Future()
    _model.set_result(_load())


def _cpu_part() -> str:
    """The host CPU, which Lambda picks per environment: 0xd0c is Graviton2, 0xd40 Graviton3,
    0xd4f Graviton4."""
    try:
        with open("/proc/cpuinfo") as f:
            return next(line for line in f if line.startswith("CPU part")).split(":")[1].strip()
    except (OSError, StopIteration):
        return "?"


_CPU_PART = _cpu_part()


def _engine() -> tuple[DecisionEngine, float]:
    """The engine, once the model has loaded, and the milliseconds waited for it. Called after the
    request is parsed, so an invalid one is refused without waiting, and outside the request's error
    handling, so a failed load is never reported as the request's fault."""
    started = time.perf_counter()
    engine = _model.result()
    return engine, (time.perf_counter() - started) * 1000


def _evaluate(engine: DecisionEngine, request: Request, waited_ms: float) -> dict[str, Any]:
    """The response, logged with the request's timings."""
    started = time.perf_counter()
    payload = engine.evaluate(request).model_dump()
    payload["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
    info = {
        "latency_ms": payload["latency_ms"],
        "load_wait_ms": round(waited_ms, 1),
        "input_tokens": payload["usage"]["input_tokens"],
        "questions": payload["usage"]["output_tokens"],
        "images": len(request.images),
        "cpu_part": _CPU_PART,
        "timings_ms": getattr(engine.backend, "last_timings", None),
    }
    _log.info("request %s", json.dumps(info))
    return payload


def _response(status: int, body: Any) -> dict[str, Any]:
    return {
        "statusCode": status,
        "headers": {"content-type": "application/json"},
        "body": json.dumps(body),
    }


def _http(event: dict[str, Any]) -> dict[str, Any]:
    path, method = event["rawPath"], event["requestContext"]["http"]["method"]
    if path not in _ROUTES:
        return _response(404, {"detail": "Not Found"})
    if method != _ROUTES[path]:
        return _response(405, {"detail": "Method Not Allowed"})
    if path == "/health":
        return _response(200, {"status": "ok", **_engine()[0].describe()})
    body = event.get("body") or ""
    try:
        if event.get("isBase64Encoded"):
            body = base64.b64decode(body)
        request = Request.model_validate_json(body)
    except (binascii.Error, ValidationError) as e:
        return _response(422, {"detail": str(e)})
    engine, waited_ms = _engine()
    try:
        return _response(200, _evaluate(engine, request, waited_ms))
    except RequestRefused as e:
        return _response(422, {"detail": str(e)})
    except Exception:
        _log.exception("request failed")
        return _response(500, {"detail": "Internal Server Error"})


def handler(event: Any, context: Any) -> dict[str, Any]:
    # A Function URL request arrives as an HTTP event, with a requestContext.http; a direct
    # invocation passes the System One request itself.
    if isinstance(event, dict) and "http" in event.get("requestContext", {}):
        return _http(event)
    request = Request.model_validate(event)
    engine, waited_ms = _engine()
    return _evaluate(engine, request, waited_ms)
