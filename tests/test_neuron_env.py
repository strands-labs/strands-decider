"""load_backend's STRANDS_NEURON_* variables reach the Neuron workers' options. Host-only: the backend
class is replaced by a stub, so no NeuronCore or worker process is involved."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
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


def test_a_rank_process_warms_mkl_on_one_thread_first(monkeypatch) -> None:
    """host_threads makes its call into MKL's vector math (VML) on one thread, then sets the
    rank's thread count: a process's first VML call on several threads can compute one
    thread's chunk at reduced accuracy, and a rank's first is its rope tables' cos."""
    import torch

    from strands_decider.backends.neuron_model import host_threads

    calls: list[tuple[str, int]] = []
    threads = {"n": torch.get_num_threads()}
    real_set, real_cos = torch.set_num_threads, torch.Tensor.cos

    def set_threads(n: int) -> None:
        threads["n"] = n
        calls.append(("threads", n))
        real_set(n)

    def cos(x: torch.Tensor) -> torch.Tensor:
        calls.append(("cos", threads["n"]))
        return real_cos(x)

    before = torch.get_num_threads()
    monkeypatch.setattr(torch, "set_num_threads", set_threads)
    monkeypatch.setattr(torch.Tensor, "cos", cos)
    try:
        host_threads(7)
    finally:
        real_set(before)
    assert calls == [("threads", 1), ("cos", 1), ("threads", 7)], calls


def test_worker_main_warms_mkl_before_it_loads_the_model(monkeypatch) -> None:
    """worker_main calls host_threads with the rank's thread count before it builds Rank, whose
    rope tables are the process's first large vector-math call."""
    import torch

    from strands_decider.backends import neuron_model

    calls: list[object] = []

    def rank(*args: object) -> None:
        calls.append("Rank")
        raise RuntimeError("no model in this test")

    monkeypatch.setattr(neuron_model, "host_threads", lambda n: calls.append(n))
    monkeypatch.setattr(neuron_model, "Rank", rank)
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR"):
        monkeypatch.setenv(name, "")  # worker_main sets them: restored after the test
    sent: list[tuple] = []
    with torch.enable_grad():  # worker_main turns grad off: restored here
        neuron_model.worker_main(0, 1, "", "", {"threads": 3}, SimpleNamespace(send=sent.append))
    assert calls == [3, "Rank"]
    assert [m[0] for m in sent] == ["error"] and "no model in this test" in sent[0][-1]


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


@pytest.mark.parametrize(
    ("kernel", "kernel_min", "want"),
    [
        (None, None, {}),
        ("1", None, {"mlp_kernel": True}),
        ("1", "0", {"mlp_kernel": True, "mlp_kernel_min": 0}),
    ],
)
def test_mlp_kernel_reaches_the_workers(monkeypatch, kernel, kernel_min, want) -> None:
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.setenv("STRANDS_NEURON_WARM", "none")
    for name, value in (
        ("STRANDS_NEURON_MLP_KERNEL", kernel),
        ("STRANDS_NEURON_MLP_KERNEL_MIN", kernel_min),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    backend = neuron.load_backend("unused", compile=False)
    got = {k: backend.opts[k] for k in ("mlp_kernel", "mlp_kernel_min") if k in backend.opts}
    assert got == want


def test_kernel_layout_weights_below_the_threshold_match_the_default_mlp() -> None:
    """With the MLP kernel on, gate and up are stored [2, in, out]; on a bucket below the kernel's
    threshold they run as two matmuls, which must equal the default [in, 2 * out] layout."""
    import torch

    from strands_decider.backends.neuron_model import _mlp_half

    g = torch.Generator().manual_seed(0)
    t, d, i = 7, 16, 24
    h, attn = torch.randn(t, d, generator=g), torch.randn(t, d, generator=g)
    w_o, w_down = torch.randn(d, d, generator=g), torch.randn(i, d, generator=g)
    gate, up = torch.randn(d, i, generator=g), torch.randn(d, i, generator=g)
    norms = [torch.rand(d, generator=g) for _ in range(3)]
    scalar = torch.tensor(0.5)

    def run(w_gu):
        return _mlp_half(h, attn, w_o, w_gu, w_down, *norms, scalar, 1e-6, lambda x: x)

    default = run(torch.cat([gate, up], 1))
    stacked = run(torch.stack([gate, up]))
    torch.testing.assert_close(stacked, default, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("value", [None, "21100"])
def test_the_old_process_group_port_is_accepted_and_ignored(monkeypatch, value) -> None:
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.setenv("STRANDS_NEURON_WARM", "none")
    if value is None:
        monkeypatch.delenv("STRANDS_NEURON_PORT", raising=False)
    else:
        monkeypatch.setenv("STRANDS_NEURON_PORT", value)
    backend = neuron.load_backend("unused", compile=False)
    assert "port" not in backend.opts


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


@pytest.mark.parametrize(("value", "want"), [(None, None), ("0", 0), ("4", 4)])
def test_host_blas_threads_reach_the_backend(monkeypatch, value, want) -> None:
    monkeypatch.setattr(neuron, "NeuronBackend", _Stub)
    monkeypatch.setenv("STRANDS_NEURON_TP", "2")
    monkeypatch.setenv("STRANDS_NEURON_WARM", "none")
    if value is None:
        monkeypatch.delenv("STRANDS_NEURON_HOST_BLAS_THREADS", raising=False)
    else:
        monkeypatch.setenv("STRANDS_NEURON_HOST_BLAS_THREADS", value)
    backend = neuron.load_backend("unused", compile=False)
    assert backend.opts.get("host_blas_threads") == want


def test_host_blas_limit_caps_the_readout_only() -> None:
    """The readout's matmul runs on one BLAS thread, and the process's pool is as it was before
    and after it (the cap is scoped to the readout, not process-wide)."""
    threadpoolctl = pytest.importorskip("threadpoolctl")

    def blas() -> list[int]:
        return [
            p["num_threads"] for p in threadpoolctl.threadpool_info() if p["user_api"] == "blas"
        ]

    before = blas()
    if not before and sys.platform == "darwin":
        pytest.skip("numpy uses Accelerate, whose threads threadpoolctl can't see")
    seen: list[list[int]] = []
    a, b = np.ones((4, 8)), np.ones((8, 3))

    class Spy(np.ndarray):
        def __matmul__(self, other):  # type: ignore[override]
            seen.append(blas())
            return np.asarray(self) @ other

    capped = neuron._HostBlas(1)
    out = capped.matmul(a.view(Spy), b)
    assert np.array_equal(out, a @ b)
    assert seen and seen[0] and all(n == 1 for n in seen[0])
    assert blas() == before
    seen.clear()
    neuron._HostBlas(0).matmul(a.view(Spy), b)
    assert seen == [before]


def test_host_blas_without_threadpoolctl_says_so_once(monkeypatch, caplog) -> None:
    """Without threadpoolctl the cap can't apply: one warning per process, and the readout
    still runs."""
    import builtins
    import logging

    real = builtins.__import__

    def no_tpc(name, *args, **kwargs):  # type: ignore[no-untyped-def]
        if name == "threadpoolctl":
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_tpc)
    monkeypatch.setattr(neuron._HostBlas, "warned", False)
    with caplog.at_level(logging.WARNING, logger=neuron.__name__):
        first = neuron._HostBlas(1)
        neuron._HostBlas(1)
        neuron._HostBlas(0)
    assert len([r for r in caplog.records if "threadpoolctl" in r.getMessage()]) == 1
    assert np.array_equal(first.matmul(np.eye(2), np.ones((2, 2))), np.ones((2, 2)))
