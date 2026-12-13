"""Benchmark workload calibration and throughput labelling."""

from __future__ import annotations

import json
import warnings

import pytest

from benchmark.runner.reporting import _throughput_subtitle
from benchmark.runner.workload import THROUGHPUT_INPUT_TOKENS, Request, Shape, Workload


class _CharTokenizer:
    """Four characters per token, so every state length is reachable."""

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        return {"input_ids": list(range(len(text) // 4))}


def _server(overhead: int):
    """A server whose minimal request reports about `overhead` tokens."""

    def measure(request: Request) -> int:
        return overhead + len(json.loads(request.body)["state"]) // 4

    return measure


def test_calibrate_warns_when_target_is_below_the_minimal_request():
    workload = Workload(_CharTokenizer())
    with pytest.warns(UserWarning, match=r"above the 256-token target"):
        workload.calibrate(_server(300))

    throughput = workload.throughput_requests(1)[0]
    assert throughput.shape == Shape(THROUGHPUT_INPUT_TOKENS)
    assert workload.manifest()["reported_token_ranges"][256]["minimum"] > 256


def test_calibrate_is_silent_when_every_target_is_reachable():
    workload = Workload(_CharTokenizer())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        workload.calibrate(_server(100))
    assert workload.manifest()["reported_token_ranges"][256]["minimum"] == 256


def _summary(requested: int, measured: int) -> dict:
    shape = {"requested_input_tokens": requested, "input_tokens": measured, "questions": 4}
    return {"closed_loop": [{"repetitions": [{"shapes": {f"{requested}t": shape}}]}]}


def test_throughput_subtitle_labels_server_reported_tokens():
    assert _throughput_subtitle({"m": _summary(256, 308)}).startswith(
        "Input tokens: 308 (target 256) "
    )
    assert _throughput_subtitle({"m": _summary(256, 256)}).startswith("Input tokens: 256 ")


def test_throughput_subtitle_keeps_the_target_within_calibration_tolerance():
    summaries = {"a": _summary(256, 255), "b": _summary(256, 257)}
    assert _throughput_subtitle(summaries).startswith("Input tokens: 256 ")
