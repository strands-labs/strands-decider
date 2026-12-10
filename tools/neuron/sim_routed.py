"""The routed-experts NKI kernel (backends/neuron_moe_nki.py) on the NKI CPU simulator, against a
numpy reference, at small shapes and routing edge cases: an expert with no tokens, one with a single
token, a partial last chunk, every token on one expert, and random top-k routing.

Needs only the `nki` package (no torch, no NeuronCore):

  NEURON_LOGICAL_NC_CONFIG=2 python tools/neuron/sim_routed.py [case ...]   (or =1: the LNC=1 kernel;
  SIM_STATIC_CHUNKS=0: every chunk in the dynamic loop)
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
P = 128
SRC = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "strands_decider"
    / "backends"
    / "neuron_moe_nki.py"
)


def load_kernel():
    spec = importlib.util.spec_from_file_location("neuron_moe_nki_sim", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, mod._build_kernel(mod.lnc(), int(os.environ.get("SIM_STATIC_CHUNKS", "1")))  # noqa: SLF001


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))


def bf16(a: np.ndarray) -> np.ndarray:
    """Round float32 to bfloat16 (round to nearest even), kept as float32."""
    b = a.astype(np.float32).view(np.uint32)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return b.view(np.float32)


def routing(case: str, t: int, el: int, rng: np.random.Generator) -> np.ndarray:
    """comb [t, el]: each token's weight for each local expert (0: not routed there)."""
    comb = np.zeros((t, el), dtype=np.float32)
    if case == "random":  # top 2 of 2*el experts, half of them local
        for i in range(t):
            for e in rng.choice(2 * el, 2, replace=False):
                if e < el:
                    comb[i, e] = rng.uniform(0.1, 1.0)
    elif (
        case == "edges"
    ):  # expert 0: none; 1: one token; 2: 130 (a partial 2nd chunk); 3: every token
        comb[5, 1] = 0.7
        comb[rng.choice(t, 130, replace=False), 2] = rng.uniform(0.1, 1.0, 130)
        comb[:, 3] = rng.uniform(0.1, 1.0, t)
    elif case == "one_expert":  # everything on expert 1, nothing elsewhere
        comb[:, 1] = rng.uniform(0.1, 1.0, t)
    elif case == "empty":  # no routed tokens at all
        pass
    else:
        raise ValueError(case)
    return comb


def inputs(comb: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, ...]:
    """What routed_experts' wrapper builds on the device, in numpy."""
    t, el = comb.shape
    idx = np.empty((el, t), dtype=np.int32)
    counts = np.zeros(el, dtype=np.int32)
    for e in range(el):
        rows = np.nonzero(comb[:, e])[0]
        counts[e] = len(rows)
        idx[e] = t + np.arange(t) % P
        idx[e, : len(rows)] = rows
    nch = np.ceil(counts / P).astype(np.int32).reshape(1, el)
    aff = np.concatenate([comb, np.zeros((P, el), np.float32)]).reshape(-1, 1)
    return x, idx.reshape(el, t // P, P), nch, aff


def reference(x, comb, e_gu, e_down):
    t, d = x.shape
    i = e_gu.shape[2] // 2
    out = np.zeros((t, d), np.float32)
    for e in range(comb.shape[1]):
        rows = np.nonzero(comb[:, e])[0]
        if len(rows):
            g = x[rows] @ e_gu[:, e]
            a = bf16(gelu_tanh(g[:, :i]) * g[:, i:])
            out[rows] += (a @ e_down[e]) * comb[rows, e, None]
    return out


def run(case: str, t: int = 256, d: int = 256, inter: int = 64, el: int = 4) -> bool:
    import nki

    _, kernel = load_kernel()
    rng = np.random.default_rng(0)
    x = bf16(rng.standard_normal((t, d)).astype(np.float32) * 0.5)
    e_gu = bf16(rng.standard_normal((d, el, 2 * inter)).astype(np.float32) * 0.05)
    e_down = bf16(rng.standard_normal((el, inter, d)).astype(np.float32) * 0.05)
    comb = routing(case, t, el, rng)
    xs, idx, nch, aff = inputs(comb, x)
    t0 = time.time()
    got = np.asarray(nki.simulate(kernel)(xs, idx, nch, aff, e_gu, e_down), dtype=np.float32)[:t]
    want = reference(x, comb, e_gu, e_down)
    scale = max(float(np.abs(want).max()), 1e-6)
    err = float(np.abs(got - want).max()) / scale
    ok = err < 2e-2 and np.isfinite(got).all()
    print(
        f"{case:10s} chunks {nch.ravel().tolist()} |want| {np.abs(want).max():.3f} |got| {np.abs(got).max():.3f} rel err {err:.2e} {'ok' if ok else 'FAIL'} ({time.time() - t0:.1f} s)",
        flush=True,
    )
    return ok


if __name__ == "__main__":
    cases = sys.argv[1:] or ["random", "edges", "one_expert", "empty"]
    ok = [run(c) for c in cases]
    ok += [run(c, t=384) for c in ("random", "edges")]  # an odd number of 128-row tiles
    sys.exit(0 if all(ok) else 1)
