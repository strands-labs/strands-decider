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


def test_fine_buckets(monkeypatch) -> None:
    """STRANDS_NEURON_BUCKETS=fine reaches the backend; the fine list pads a 5,000-token joint
    prompt to 5,120 (as the default does) and a 6,300-token one to 6,400 (default: 7,168)."""
    from strands_decider.backends import neuron

    seen = {}

    class _Stub:
        def __init__(self, path, *, tp, compile, max_length, opts):
            seen.update(opts)

    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.setenv("STRANDS_NEURON_WARM", "none")
    monkeypatch.setenv("STRANDS_NEURON_BUCKETS", "fine")
    neuron.load_backend("unused", compile=False)
    assert seen.get("fine_buckets") is True
    fine = neuron.TOKEN_BUCKETS_FINE
    assert list(fine) == sorted(set(fine)) and fine[-1] == neuron.TOKEN_BUCKETS[-1]
    for n, want_fine, want_default in ((5000, 5120, 5120), (6300, 6400, 7168)):
        qs = [[1] * (n - 10)]
        assert (
            int(neuron.pack_joint([1] * 10, qs, pad_id=0, token_buckets=fine)["question_bucket"])
            == want_fine
        )
        assert int(neuron.pack_joint([1] * 10, qs, pad_id=0)["question_bucket"]) == want_default
