"""Routed experts (backends/neuron_moe_nki): its plain-torch reference, which computes each local
expert on the tokens routed to it only, equals the dense-masked experts; and the mixture-of-experts
feed-forward switches to the routed path from `routed_min` tokens. Host-only, float32: the NKI
kernel itself is checked on a NeuronCore by tests/test_neuron_device.py."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

D, INTER, E, EL, K = 32, 12, 8, 4, 2  # hidden, expert intermediate, experts, local experts, top k


def _experts(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    e_gu = torch.randn(D, EL, 2 * INTER, generator=g) * 0.2  # the model's layout [D, n, gate | up]
    e_down = torch.randn(EL, INTER, D, generator=g) * 0.2
    return g, e_gu, e_down


def _comb(g, t: int):
    """Each token's weights for the EL local experts out of its top K of E: 0 where the expert
    isn't among them (local expert 3 gets no tokens; some tokens get no local expert)."""
    ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(t)])
    ids[ids == 3] = 7
    w = torch.rand(t, K, generator=g) + 0.1
    return ((ids[:, :, None] == torch.arange(EL)[None, None]).float() * w[:, :, None]).sum(1)


def _dense(x, comb, e_gu, e_down):
    t = x.shape[0]
    h = torch.matmul(x, e_gu.reshape(D, EL * 2 * INTER)).reshape(t, EL, 2 * INTER)
    a = torch.nn.functional.gelu(h[..., :INTER], approximate="tanh") * h[..., INTER:]
    return torch.matmul(
        (a * comb[:, :, None]).reshape(t, EL * INTER), e_down.reshape(EL * INTER, D)
    )


@pytest.mark.parametrize("t", [1, 37, 130])
def test_reference_matches_dense_experts(t: int) -> None:
    from strands_decider.backends.neuron_moe_nki import routed_experts_reference

    g, e_gu, e_down = _experts()
    x = torch.randn(t, D, generator=g)
    comb = _comb(g, t)
    assert (comb[:, 3] == 0).all()
    got = routed_experts_reference(x, comb, e_gu, e_down)
    assert got.dtype == torch.float32 and got.shape == (t, D)
    torch.testing.assert_close(got, _dense(x, comb, e_gu, e_down), rtol=1e-5, atol=1e-5)


def _moe_weights(g):
    """One layer's mixture-of-experts weights in MOE_NAMES order (this rank: experts 0..EL-1)."""
    _, e_gu, e_down = _experts(1)
    r_proj = torch.randn(D, E, generator=g)
    norms = [1.0 + 0.2 * torch.randn(D, generator=g) for _ in range(3)]
    return (
        r_proj,
        1.0 + 0.2 * torch.randn(D, generator=g),
        1.0 + 0.2 * torch.rand(E, generator=g),
        e_gu,
        e_down,
        *norms,
        torch.arange(EL, dtype=torch.float32),
    )


@pytest.mark.parametrize(("routed_min", "routed"), [(0, False), (16, True), (17, False)])
def test_ffn_moe_routes_from_routed_min(monkeypatch, routed_min: int, routed: bool) -> None:
    from strands_decider.backends import neuron_moe_nki
    from strands_decider.backends.neuron_model import _ffn_moe

    calls = []

    def fake(x, comb, e_gu, e_down):
        calls.append(x.shape[0])
        return neuron_moe_nki.routed_experts_reference(x, comb, e_gu, e_down)

    monkeypatch.setattr(neuron_moe_nki, "routed_experts", fake)
    g = torch.Generator().manual_seed(2)
    h = torch.randn(16, D, generator=g)
    w_gu, w_down = torch.randn(D, 2 * 10, generator=g) * 0.2, torch.randn(10, D, generator=g) * 0.2
    ln_pre, ln_post = (
        1.0 + 0.1 * torch.randn(D, generator=g),
        1.0 + 0.1 * torch.randn(D, generator=g),
    )
    moe_w = _moe_weights(g)

    def ffn(rmin: int):
        return _ffn_moe(h, w_gu, w_down, ln_pre, ln_post, moe_w, 1e-6, lambda x: x, None, K, rmin)

    with torch.no_grad():
        want = ffn(0)
        assert calls == []
        got = ffn(routed_min)
    assert calls == ([16] if routed else [])
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def _edge_comb(case: str, t: int, g) -> torch.Tensor:
    """Routing edge cases for the kernel: `edges` gives local expert 0 no tokens, expert 1 one,
    expert 2 130 (a partial second chunk) and expert 3 every token; `one_expert` puts every
    token on expert 1 only; `empty` routes nothing to this rank."""
    comb = torch.zeros(t, EL)
    if case == "edges":
        comb[5, 1] = 0.7
        comb[torch.randperm(t, generator=g)[:130], 2] = torch.rand(130, generator=g) + 0.1
        comb[:, 3] = torch.rand(t, generator=g) + 0.1
    elif case == "one_expert":
        comb[:, 1] = torch.rand(t, generator=g) + 0.1
    return comb


@pytest.mark.neuron
@pytest.mark.parametrize(
    ("t", "case"),
    [(200, "random"), (512, "random"), (384, "edges"), (256, "one_expert"), (256, "empty")],
)
def test_kernel_matches_reference_on_a_neuroncore(t: int, case: str) -> None:
    """The NKI kernel (routed_experts) on one NeuronCore against the reference on the host, in
    bf16: T = 200 pads to 256 tokens; T = 384 is an odd number of 128-row tiles; `random` leaves
    local expert 3 with no tokens; see _edge_comb for the others."""
    from neuron_support import NEURON

    if not NEURON:
        pytest.skip("needs a Trainium instance (torch_neuronx and /dev/neuron*)")
    from strands_decider.backends.neuron_moe_nki import (
        _kernels,
        routed_experts,
        routed_experts_reference,
    )

    _kernels()  # wrapped outside the trace (neuron_moe_nki._kernels)

    d, inter = 256, 64  # the kernel wants whole 128-row tiles of D and an even half of I
    g = torch.Generator().manual_seed(3)
    x = (torch.randn(t, d, generator=g) * 0.5).to(torch.bfloat16)
    e_gu = (torch.randn(d, EL, 2 * inter, generator=g) * 0.05).to(torch.bfloat16)
    e_down = (torch.randn(EL, inter, d, generator=g) * 0.05).to(torch.bfloat16)
    comb = _comb(g, t) if case == "random" else _edge_comb(case, t, g)
    want = routed_experts_reference(x.float(), comb, e_gu.float(), e_down.float())
    dev = torch.device("neuron", 0)
    f = torch.compile(routed_experts, backend="neuron", fullgraph=True, dynamic=False)
    with torch.no_grad():
        got = f(x.to(dev), comb.to(dev), e_gu.to(dev), e_down.to(dev)).cpu().float()
    assert got.shape == (t, d)
    if case == "empty":
        assert float(got.abs().max()) == 0.0
    else:
        assert float((got - want).abs().max() / want.abs().max()) < 2e-2


@pytest.mark.neuron
def test_long_prompts_on_a_neuroncore(monkeypatch) -> None:
    """Past ROWS_MAX rows find_nonzero_indices can't hold the prompt as one chunk: at LNC=2 it
    takes FNZ_CHUNK-token chunks, at LNC=1 the kernel runs on slices. Here ROWS_MAX = FNZ_CHUNK =
    256 over 640 tokens: three chunks (LNC=2) or three slices (LNC=1)."""
    from neuron_support import NEURON

    if not NEURON:
        pytest.skip("needs a Trainium instance (torch_neuronx and /dev/neuron*)")
    from strands_decider.backends import neuron_moe_nki as m

    m._kernels()
    monkeypatch.setattr(m, "ROWS_MAX", 256)
    monkeypatch.setattr(m, "FNZ_CHUNK", 256)
    t, d, inter = 640, 256, 64
    g = torch.Generator().manual_seed(5)
    x = (torch.randn(t, d, generator=g) * 0.5).to(torch.bfloat16)
    e_gu = (torch.randn(d, EL, 2 * inter, generator=g) * 0.05).to(torch.bfloat16)
    e_down = (torch.randn(EL, inter, d, generator=g) * 0.05).to(torch.bfloat16)
    comb = _comb(g, t)
    want = m.routed_experts_reference(x.float(), comb, e_gu.float(), e_down.float())
    dev = torch.device("neuron", 0)
    f = torch.compile(m.routed_experts, backend="neuron", fullgraph=True, dynamic=False)
    with torch.no_grad():
        got = f(x.to(dev), comb.to(dev), e_gu.to(dev), e_down.to(dev)).cpu().float()
    assert got.shape == (t, d)
    assert float((got - want).abs().max() / want.abs().max()) < 2e-2
