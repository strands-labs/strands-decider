"""The System One API of the image's model checkpoint, as an AWS Lambda function (README.md).

A Function URL request gets GET /health and POST /v1/systemone. A direct invocation passes a System
One request as the event and gets the response back. model.py loads the checkpoint into llama.cpp.
With SnapStart, the model loads before the snapshot, and new environments restore from it
(README.md, SnapStart).

A ValueError is the request's fault: an invalid request, an image that can't be read, or a request
over a limit, each refused before any token runs. Through the Function URL it gets a 422 and
anything else a 500; a direct invocation raises it, and Lambda reports a function error.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

# The environment's start, before the imports below, which take a second or two.
_STARTED = time.time()

from model import Model  # noqa: E402

from strands_decider.core import Request  # noqa: E402

_log = logging.getLogger("decider")
_log.setLevel(logging.INFO)

_MODEL_DIR = os.environ.get("DECIDER_MODEL_DIR", "/opt/model")  # the Dockerfile's, unless set
# "on-demand", "provisioned-concurrency" or "snap-start".
_INIT_TYPE = os.environ.get("AWS_LAMBDA_INITIALIZATION_TYPE", "")
_ROUTES = {"/health": "GET", "/v1/systemone": "POST"}
# The most tokens a request may forward, the state once plus every question, unless
# DECIDER_MAX_REQUEST_TOKENS sets it (0: no limit). It keeps the slowest request measured within
# the function's timeout (README.md, Limits).
_DEFAULT_MAX_REQUEST_TOKENS = 16384


_loaded_at = 0.0  # when the model finished loading


def _load() -> Model:
    global _loaded_at
    raw = os.environ.get("DECIDER_MAX_REQUEST_TOKENS", "")
    limit = int(raw) if raw else _DEFAULT_MAX_REQUEST_TOKENS
    if limit < 0:  # checked before the model loads, so a misconfiguration fails at once
        raise ValueError(f"DECIDER_MAX_REQUEST_TOKENS must be 0 (no limit) or more, not {limit}")
    model = Model(_MODEL_DIR, limit or None)
    _loaded_at = time.time()
    return model


def _exit_if_failed(future: Future) -> None:
    # Every invocation would fail; exit, and Lambda replaces the environment.
    if future.exception() is not None:
        _log.error("model load failed", exc_info=future.exception())
        os._exit(1)


# On demand, the model loads in a background thread: Lambda gives an on-demand init 10 s, and every
# invocation waits for the load. With provisioned concurrency it loads at import, and with SnapStart
# too, before the snapshot: Lambda gives that init the function's timeout.
if _INIT_TYPE == "on-demand":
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
# What the first invocation in this environment logs, to measure cold starts by.
_ENVIRONMENT: dict[str, Any] = {"init_type": _INIT_TYPE}

if _INIT_TYPE == "snap-start":
    # The host the snapshot was taken on: numpy chose its kernels for this CPU at import, and a
    # restore may be on an older one.
    _ENVIRONMENT["snapshot_cpu_part"] = _CPU_PART
    _log.info("model loaded for the snapshot, on CPU part %s", _CPU_PART)
    # The Lambda base image's runtime hooks. A restored environment can be on another host, with
    # another CPU, and its clock has moved on from the snapshot's.
    from snapshot_restore_py import register_after_restore

    @register_after_restore
    def _after_restore() -> None:
        global _CPU_PART, _STARTED
        _CPU_PART, _STARTED = _cpu_part(), time.time()
        _ENVIRONMENT["restored"] = True
        _log.info("restored from the snapshot, on CPU part %s", _CPU_PART)


def _evaluate(request: Request) -> dict[str, Any]:
    """The response, logged with the request's timings."""
    started = time.perf_counter()
    model = _model.result()
    waited_ms = (time.perf_counter() - started) * 1000
    started = time.perf_counter()
    payload = model.evaluate(request)
    payload["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
    info = {
        "latency_ms": payload["latency_ms"],
        "load_wait_ms": round(waited_ms, 1),
        "input_tokens": payload["usage"]["input_tokens"],
        "questions": payload["usage"]["output_tokens"],
        "images": len(request.images),
        "cpu_part": _CPU_PART,
        "timings_ms": model.llama.last_timings,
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
        return _response(200, _model.result().health())
    body = event.get("body") or ""
    try:
        if event.get("isBase64Encoded"):
            body = base64.b64decode(body)
        return _response(200, _evaluate(Request.model_validate_json(body)))
    except ValueError as e:  # pydantic's ValidationError is one
        return _response(422, {"detail": str(e)})
    except Exception:
        _log.exception("request failed")
        return _response(500, {"detail": "Internal Server Error"})


def _log_first_invocation(started: float) -> None:
    """After the environment's first invocation, once its model has loaded: seconds from the
    environment's start (or restore) to that invocation, and to the model being ready."""
    if "first_invocation_s" in _ENVIRONMENT or not _model.done() or _model.exception():
        return
    _ENVIRONMENT["first_invocation_s"] = round(started - _STARTED, 1)
    _ENVIRONMENT["ready_s"] = round(max(_loaded_at - _STARTED, 0.0), 1)
    _ENVIRONMENT["cpu_part"] = _CPU_PART
    _log.info("environment %s", json.dumps(_ENVIRONMENT))


def handler(event: Any, context: Any) -> dict[str, Any]:
    started = time.time()
    try:
        # A Function URL request arrives as an HTTP event, with a requestContext.http; a direct
        # invocation passes the System One request itself.
        if isinstance(event, dict) and "http" in event.get("requestContext", {}):
            return _http(event)
        return _evaluate(Request.model_validate(event))
    finally:
        _log_first_invocation(started)
