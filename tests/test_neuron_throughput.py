"""tools/neuron/throughput.py sends every request equally often, whatever the number of clients.
Host-only: `post` is replaced, so no server or NeuronCore is involved."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
from collections import Counter
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "neuron" / "throughput.py"


@pytest.mark.parametrize("rounds", [1, 2])
@pytest.mark.parametrize("ports", ["8100", "8100,8101,8102"])
@pytest.mark.parametrize("clients", [1, 2, 4, 8, 16])
def test_each_copy_answers_every_request_the_same_number_of_times(
    monkeypatch, tmp_path, clients, ports, rounds
) -> None:
    spec = importlib.util.spec_from_file_location("neuron_throughput", TOOL)
    assert spec is not None and spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    copies = len(ports.split(","))
    sent: list[tuple[str, int]] = []
    in_flight: Counter[str] = Counter()
    most: Counter[str] = Counter()
    lock = threading.Lock()
    # The first request of every client waits for all the others', so they are in flight together.
    together = threading.Barrier(copies * clients)

    def post(url: str, body: bytes, timeout: float) -> float:
        with lock:
            first = len(sent) < copies * clients
            sent.append((url, json.loads(body)["n"]))
            in_flight[url] += 1
            most[url] = max(most[url], in_flight[url])
        if first:
            together.wait(timeout=10)
        with lock:
            in_flight[url] -= 1
        return 0.001

    monkeypatch.setattr(tool, "post", post)
    reqs = tmp_path / "reqs.jsonl"
    reqs.write_text("".join(json.dumps({"n": n}) + "\n" for n in range(231)))
    out = tmp_path / "out.json"
    argv = ["throughput.py", "--requests", str(reqs), "--ports", ports, "--out", str(out)]
    argv += ["--clients", str(clients), "--rounds", str(rounds), "--skip-warm", "--skip-serial"]
    monkeypatch.setattr(sys, "argv", argv)
    tool.main()

    res = json.loads(out.read_text())
    assert res["errors"] == []
    assert res["loaded"]["n"] == copies * 231 * rounds
    times = Counter(sent)
    assert len(times) == copies * 231
    assert set(times.values()) == {rounds}
    assert len(most) == copies
    assert set(most.values()) == {clients}
