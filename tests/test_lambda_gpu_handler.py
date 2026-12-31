"""The Lambda GPU handler (deploy/lambda-gpu/function/handler.py) on a batch, against the deadline."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

HANDLER = Path(__file__).resolve().parents[1] / "deploy" / "lambda-gpu" / "function" / "handler.py"


class Clock:
    """An invocation's context, on a clock that only the fake server moves."""

    def __init__(self, limit: float):
        self.limit, self.now = limit, 0.0

    def get_remaining_time_in_millis(self) -> int:
        return int((self.limit - self.now) * 1000)


@pytest.fixture
def handler():
    spec = importlib.util.spec_from_file_location("lambda_gpu_handler", HANDLER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _serve(handler, monkeypatch, clock: Clock, seconds: float) -> list[bytes]:
    """A server that takes `seconds` per request. Returns the requests it gets."""
    received: list[bytes] = []

    def forward(body: bytes, timeout: float) -> dict:
        received.append(body)
        clock.now += min(seconds, timeout)
        if seconds > timeout:
            raise TimeoutError
        return {"answers": {}}

    monkeypatch.setattr(handler, "_forward", forward)
    return received


def _batch(size: int) -> dict:
    return {"Records": [{"messageId": f"m{i}", "body": f'{{"n": {i}}}'} for i in range(size)]}


def test_a_batch_reports_its_unfinished_records_before_the_deadline(handler, monkeypatch):
    clock = Clock(limit=10)
    received = _serve(handler, monkeypatch, clock, seconds=3)
    result = handler.handler(_batch(5), clock)
    assert result == {"batchItemFailures": [{"itemIdentifier": "m3"}, {"itemIdentifier": "m4"}]}
    assert len(received) == 3  # nothing is sent once the time is up
    assert clock.now < clock.limit


def test_a_record_that_hangs_ends_before_the_deadline(handler, monkeypatch):
    clock = Clock(limit=10)
    _serve(handler, monkeypatch, clock, seconds=60)
    result = handler.handler(_batch(3), clock)
    assert [f["itemIdentifier"] for f in result["batchItemFailures"]] == ["m0", "m1", "m2"]
    assert clock.now < clock.limit


def test_a_batch_that_fits_returns_every_answer(handler, monkeypatch):
    clock = Clock(limit=900)
    _serve(handler, monkeypatch, clock, seconds=1)
    assert handler.handler(_batch(4), clock) == {"results": [{"answers": {}}] * 4}
