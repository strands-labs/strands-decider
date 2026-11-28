"""load_backend's STRANDS_NEURON_* variables reach the Neuron workers' options. Host-only: the backend
class is replaced by a stub, so no NeuronCore or worker process is involved."""

from __future__ import annotations

import pytest

from strands_decider.backends import neuron


class _Stub:
    def __init__(self, path, *, tp, compile, max_length, opts):
        self.path, self.tp, self.opts = path, tp, opts


@pytest.mark.parametrize(("value", "threads"), [(None, None), ("1", 1), ("3", 3)])
def test_threads_reach_the_workers(monkeypatch, value, threads) -> None:
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.setenv("STRANDS_NEURON_WARM", "none")
    if value is None:
        monkeypatch.delenv("STRANDS_NEURON_THREADS", raising=False)
    else:
        monkeypatch.setenv("STRANDS_NEURON_THREADS", value)
    backend = neuron.load_backend("unused", compile=False)
    assert backend.tp == 2
    assert backend.opts.get("threads") == threads


@pytest.mark.parametrize(("value", "routed_min"), [(None, None), ("2048", 2048), ("0", 0)])
def test_moe_routed_reaches_the_workers(monkeypatch, value, routed_min) -> None:
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.setenv("STRANDS_NEURON_WARM", "none")
    if value is None:
        monkeypatch.delenv("STRANDS_NEURON_MOE_ROUTED", raising=False)
    else:
        monkeypatch.setenv("STRANDS_NEURON_MOE_ROUTED", value)
    backend = neuron.load_backend("unused", compile=False)
    assert backend.opts.get("moe_routed_min") == routed_min
