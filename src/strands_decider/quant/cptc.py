"""Computed Permutation Trellis Coding (CPTC), from Balin et al., "Computed Permutation Trellis
Coding: Near-Optimal Quantization from Two Multiplications and a 64-Byte Table", arXiv 2611.22019.

A block of T values is stored as T*K bits. Value t is decoded from the 16-bit window of the
bitstream that starts at bit t*K (little-endian, wrapping round the block: the code is
tail-biting). The window q is multiplied by two 16-bit coefficients a0 and a1, the top Q bits of
the two products are added, and the sum indexes a table of 2**(Q+1) - 1 values (Algorithm 1).
Only the low L bits of the window carry information, because the coefficients end in 16 - L
zeros: L is the trellis depth. The encoder is a Viterbi search over the 2**L states for the walk
with the lowest squared error, run twice per block so the walk closes into a cycle (Appendix A.1).

This module is a PyTorch reference implementation. It does not include the paper's fused kernels.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any

import torch

LMAX = 16  # multiplier width; the window is always 16 bits
Q = 6  # tap width: the table has 2**(Q+1) - 1 = 127 entries, 64 stored under the mirror fold
TABLE_SIZE = 2 ** (Q + 1) - 1
BLOCK = 256  # values per tail-biting block, a 16 x 16 tile of a weight matrix

# Table 6 of the paper: the coefficient pairs (a0, a1), in the 16-bit form of Algorithm 1, for
# each trellis depth L and bit width K. For L <= 6 one pair serves every K.
_SMALL = {2: (0x0000, 0xC000), 3: (0x0000, 0xA000), 4: (0x0000, 0x5000)}
_SMALL |= {5: (0x0000, 0x2800), 6: (0x0000, 0xA400)}
# Columns: K = 1, 2, 3, 4, 5, 6, then the unified pair.
_TABLE6 = {
    7: "7A00,7A00 3A00,3A00 A200,A200 6200,C400 2E00,5C00 0200,0400 6200,C400",
    8: "8700,8700 7A00,BD00 6100,6100 1B00,3600 7700,DC00 0400,8100 9700,AE00",
    9: "8580,8580 4280,4280 E180,E180 6100,B080 6500,9280 CC80,D900 9900,AC80",
    10: "8940,8940 41C0,41C0 8A80,9540 39C0,4E00 1A40,A400 1380,99C0 A880,C440",
    11: "7920,7920 41E0,41E0 7480,AD20 5D00,B3A0 6040,A820 1400,C0A0 9BE0,A7C0",
    12: "5F60,6BB0 77D0,C7A0 7DA0,E2D0 81D0,EE80 6810,A020 7020,9410 4550,82A0",
    13: "61C8,6F20 3490,8C48 8320,DCC8 51C0,DE38 D820,F008 3008,7C10 43F8,83F0",
    14: "6BBC,7178 7708,C884 74B0,AB2C 6D20,82A4 07F0,CFFC 5008,E404 7E48,C824",
    15: "6B6E,73DC 792E,C75C 1D48,8252 11CA,5E50 9808,A002 5A84,9DC2 483E,677C",
    16: "9097,97AE 7AE6,C8B3 7474,AB1D 6A78,85CF 1C04,3C01 0AEE,D337 9282,A981",
}


def _pair(text: str) -> tuple[int, int]:
    a0, a1 = text.split(",")
    return int(a0, 16), int(a1, 16)


COEFFICIENTS: dict[int, list[tuple[int, int]]] = {
    L: [_pair(p) for p in row.split()] for L, row in _TABLE6.items()
}


def coefficients(depth: int, bits: int) -> tuple[int, int]:
    """The pair of Table 6 for trellis depth `depth` (L) and `bits` per value (K)."""
    if not 1 <= bits <= 6:
        raise ValueError(f"CPTC codes 1 to 6 bits per value, not {bits}")
    if depth < bits:
        raise ValueError(f"trellis depth {depth} is below the bit width {bits}")
    if depth in _SMALL:
        return _SMALL[depth]
    if depth not in COEFFICIENTS:
        raise ValueError(f"Table 6 has no pair for trellis depth {depth} (2 to 16)")
    return COEFFICIENTS[depth][bits - 1]


def depth_of(a0: int, a1: int) -> int:
    """L = 16 - ctz(a0 | a1): the bits of the window the pair reads."""
    x = a0 | a1
    return LMAX - ((x & -x).bit_length() - 1)


def table_index(q: torch.Tensor, a0: int, a1: int) -> torch.Tensor:
    """Algorithm 1, lines 2 to 4: the table index of each 16-bit window q (an int64 tensor)."""
    mask = (1 << LMAX) - 1
    shift = LMAX - Q
    return (((q * a0) & mask) >> shift) + (((q * a1) & mask) >> shift)


def state_values(depth: int, a0: int, a1: int, table: torch.Tensor) -> torch.Tensor:
    """The decoded value of every one of the 2**L states, in state order."""
    q = torch.arange(1 << depth, dtype=torch.int64, device=table.device)
    return table[table_index(q, a0, a1)]


@dataclass(frozen=True)
class Code:
    """One CPTC configuration: bit width, trellis depth, coefficient pair and table."""

    bits: int
    depth: int
    a0: int
    a1: int
    table: torch.Tensor  # TABLE_SIZE values, mirror-symmetric

    @classmethod
    def make(cls, bits: int, depth: int, table: torch.Tensor) -> Code:
        a0, a1 = coefficients(depth, bits)
        if table.numel() != TABLE_SIZE:
            raise ValueError(f"a CPTC table holds {TABLE_SIZE} values, not {table.numel()}")
        return cls(bits, depth, a0, a1, table.float().flatten())

    def states(self, device: torch.device | str | None = None) -> torch.Tensor:
        return state_values(self.depth, self.a0, self.a1, self.table.to(device))

    def to_dict(self) -> dict[str, object]:
        return {
            "bits": self.bits,
            "depth": self.depth,
            "a0": self.a0,
            "a1": self.a1,
            "table": [float(v) for v in self.table.tolist()],
        }

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> Code:
        table = torch.tensor(d["table"], dtype=torch.float32)
        code = cls(int(d["bits"]), int(d["depth"]), int(d["a0"]), int(d["a1"]), table)  # type: ignore[call-overload]
        if (code.a0, code.a1) != coefficients(code.depth, code.bits):
            raise ValueError(f"coefficients {code.a0:#06x},{code.a1:#06x} are not Table 6's")
        if table.shape != (TABLE_SIZE,):
            raise ValueError(f"a CPTC table holds {TABLE_SIZE} values, not {list(table.shape)}")
        return code


# ---------------------------------------------------------------- bitstream


def pack(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Codes [B, T] (each below 2**bits) -> the bitstream [B, T*bits/32] as int32 words:
    code t at bits t*bits .. t*bits+bits-1, bit 0 of word 0 first (Figure 6)."""
    b, t = codes.shape
    if (t * bits) % 32:
        raise ValueError(f"a block of {t} values at {bits} bits does not fill whole words")
    shifts = torch.arange(bits, device=codes.device)
    stream = ((codes.long().unsqueeze(-1) >> shifts) & 1).reshape(b, t * bits // 32, 32)
    words = (stream << torch.arange(32, device=codes.device)).sum(-1)
    return torch.where(words >= 1 << 31, words - (1 << 32), words).to(torch.int32)


def windows(words: torch.Tensor, bits: int) -> torch.Tensor:
    """The 16-bit window of every value of each block (Algorithm 2, line 3), from the words
    [B, W]: int64 [B, W*32/bits]. The block is tail-biting, so the last windows read its start."""
    w = words.long() & 0xFFFFFFFF
    w = torch.cat([w, w[:, :1]], dim=1)  # the tail-biting copy of the first word
    n = words.shape[1] * 32 // bits
    pos = torch.arange(n, device=words.device) * bits
    idx, off = pos >> 5, pos & 31
    pair = w[:, idx] | (w[:, idx + 1] << 32)
    return (pair >> off) & ((1 << LMAX) - 1)


def decode(words: torch.Tensor, code: Code) -> torch.Tensor:
    """Algorithm 2: the values [B, T] of the blocks in `words` [B, W]."""
    q = windows(words, code.bits)
    return code.table.to(words.device)[table_index(q, code.a0, code.a1)]


# ---------------------------------------------------------------- encoder


def _advance(
    best: torch.Tensor, w: torch.Tensor, sv: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """len(w[0]) trellis steps. `best` [B, 2**(L-K)] is the lowest cost of a walk into each group
    of states that share their low L-K bits, `w` [B, n] the next n values and `sv` [2**(L-K),
    2**K] the state values, successors' groups first. Returns the next `best` and the arg of each
    minimum [n, B, 2**(L-K)]. The 2**L costs are an intermediate only, so a compiler can fuse a
    step into one kernel that never writes them to memory."""
    b, (low, fan) = w.shape[0], sv.shape
    args = []
    for i in range(w.shape[1]):
        # State s = (p << K) | u costs its own error plus best[s & mask]: `best`, 2**K times over.
        into = best.unsqueeze(1).expand(b, fan, low).reshape(b, low, fan)
        best, arg = ((w[:, i, None, None] - sv) ** 2 + into).min(dim=-1)
        args.append(arg.to(torch.uint8))
    return best, torch.stack(args)


def _retrace(
    s: torch.Tensor, back: torch.Tensor, mask: int, bits: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The states [B, n] before state s [B], from the n steps' args `back` [n, B, 2**(L-K)]."""
    walk = []
    for i in range(back.shape[0] - 1, -1, -1):
        p = s & mask
        s = (p << bits) | back[i].gather(1, p.unsqueeze(1)).squeeze(1).long()
        walk.append(s)
    return s, torch.stack(walk[::-1], dim=1)


STEPS = 16  # trellis steps per compiled call


@functools.cache
def _compiled() -> tuple[Any, Any]:
    return torch.compile(_advance, dynamic=True), torch.compile(_retrace, dynamic=True)


def _viterbi(
    w: torch.Tensor,
    states: torch.Tensor,
    depth: int,
    bits: int,
    start: torch.Tensor | None,
    *,
    compiled: bool = False,
) -> torch.Tensor:
    """The lowest-error state walk s_0 .. s_{T-1} for values w [B, T], with s_t the L bits of
    the stream from bit t*K. Consecutive states share L-K bits: s_{t-1} >> K is the low L-K bits
    of s_t. With `start` [B], s_0 is pinned and the walk must close into a cycle on it.
    `compiled` runs the steps through torch.compile."""
    b, t = w.shape
    low = 1 << (depth - bits)  # prefixes shared between neighbouring states
    fan = 1 << bits
    mask = low - 1
    big = torch.finfo(torch.float32).max / 4
    advance, retrace = _compiled() if compiled else (_advance, _retrace)
    cost = (w[:, :1] - states) ** 2  # [B, 2**L]
    if start is not None:
        keep = torch.zeros_like(cost, dtype=torch.bool)
        keep[torch.arange(b, device=w.device), start] = True
        cost = torch.where(keep, cost, torch.full_like(cost, big))
    back = torch.empty(t - 1, b, low, dtype=torch.uint8, device=w.device)
    best, arg = cost.view(b, low, fan).min(dim=-1)
    back[0] = arg.to(torch.uint8)
    sv = states.view(low, fan)
    for i in range(1, t - 1, STEPS):
        j = min(i + STEPS, t - 1)
        best, back[i:j] = advance(best, w[:, i:j], sv)
    if start is not None:
        # Closure: the stream past T*K bits wraps to the start, so s_{T-1} >> K = s_0's low bits.
        tail = ((start & mask) << bits).unsqueeze(1) + torch.arange(fan, device=w.device)
    else:
        tail = torch.arange(1 << depth, device=w.device).expand(b, -1)
    cost = (w[:, t - 1 :] - states[tail]) ** 2 + best.gather(1, tail & mask)
    s = tail.gather(1, cost.argmin(dim=1, keepdim=True)).squeeze(1)
    path = torch.empty(b, t, dtype=torch.int64, device=w.device)
    path[:, t - 1] = s
    for j in range(t - 1, 0, -STEPS):
        i = max(j - STEPS, 0)
        s, path[:, i:j] = retrace(s, back[i:j], mask, bits)
    return path


def encode(
    w: torch.Tensor, code: Code, *, states: torch.Tensor | None = None, compiled: bool = False
) -> torch.Tensor:
    """Tail-biting Viterbi encoding of blocks w [B, T] -> codes [B, T] (uint8, below 2**K).

    Two passes (Appendix A.1): one over the block rotated by T/2, whose walk fixes the state at
    the seam, and one over the block itself with its first state pinned to that state."""
    t = w.shape[1]
    if t * code.bits < code.depth:
        raise ValueError("a block must hold at least as many bits as the trellis depth")
    sv = code.states(w.device) if states is None else states
    w = w.float()
    rotated = torch.roll(w, shifts=-(t // 2), dims=1)
    seam = _viterbi(rotated, sv, code.depth, code.bits, None, compiled=compiled)
    seam = seam[:, t - t // 2]
    path = _viterbi(w, sv, code.depth, code.bits, seam, compiled=compiled)
    return (path & ((1 << code.bits) - 1)).to(torch.uint8)


def quantize(
    w: torch.Tensor, code: Code, *, chunk: int = 4096, compiled: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode blocks w [B, T] and decode them back: (packed words [B, W], values [B, T])."""
    sv = code.states(w.device)
    words, values = [], []
    for i in range(0, w.shape[0], chunk):
        packed = pack(encode(w[i : i + chunk], code, states=sv, compiled=compiled), code.bits)
        words.append(packed)
        values.append(decode(packed, code))
    return torch.cat(words), torch.cat(values)


# ---------------------------------------------------------------- tables


def effective_bits(mse: float) -> float:
    """Keff = -log4(D) on a unit-variance Gaussian source (Equation 1)."""
    return -math.log(mse, 4)


def _normal_icdf(p: torch.Tensor) -> torch.Tensor:
    return math.sqrt(2.0) * torch.erfinv(2 * p.clamp(1e-12, 1 - 1e-12) - 1)


def start_table(depth: int, bits: int) -> torch.Tensor:
    """Equation 2, rescaled: cell i holds the Gaussian's mean over its slice of the index law,
    times sqrt((1 + 2/n)(1 - 4**-K)) with n = L - K + 1 (Appendix A.2)."""
    a0, a1 = coefficients(depth, bits)
    q = torch.arange(1 << depth, dtype=torch.int64)
    hist = torch.bincount(table_index(q, a0, a1), minlength=TABLE_SIZE).double()
    cdf = torch.cat([torch.zeros(1, dtype=torch.float64), hist.cumsum(0) / hist.sum()])
    lo, hi = cdf[:-1], cdf[1:]
    # E[X | F(X) in [lo, hi]] = (phi(F^-1(lo)) - phi(F^-1(hi))) / (hi - lo)
    z_lo, z_hi = _normal_icdf(lo), _normal_icdf(hi)
    pdf = lambda z: torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)  # noqa: E731
    mean = torch.where(
        hi > lo,
        (pdf(z_lo) - pdf(z_hi)) / (hi - lo).clamp_min(1e-300),
        torch.zeros_like(lo),
    )
    n = depth - bits + 1
    return (mean * math.sqrt((1 + 2 / n) * (1 - 4.0**-bits))).float()


def generate_table(
    depth: int,
    bits: int,
    *,
    samples: int = 1 << 20,
    rounds: int = 12,
    damped: int = 4,
    seed: int = 0,
    device: str | torch.device = "cpu",
    compiled: bool = False,
) -> tuple[Code, float]:
    """Lloyd's iteration on the trellis for a standard-normal target (Section 3.3): encode the
    samples with the current table, set each entry to the mean of the samples whose state indexes
    it (mirrored cells pooled), and keep the table that scores best on held-out samples. Returns
    the code and its held-out effective bits. The paper runs 2**22 samples for 30 rounds and 20
    damped ones; `samples` and `rounds` trade that fidelity for time."""
    if samples < BLOCK:
        raise ValueError(f"a table needs at least one block of {BLOCK} samples, not {samples}")
    g = torch.Generator(device="cpu").manual_seed(seed)
    train = torch.randn(samples // BLOCK, BLOCK, generator=g).to(device)
    held = torch.randn(max(samples // (4 * BLOCK), 64), BLOCK, generator=g).to(device)
    table = start_table(depth, bits).to(device)
    a0, a1 = coefficients(depth, bits)
    mirror = torch.arange(TABLE_SIZE - 1, -1, -1, device=device)

    def score(t: torch.Tensor) -> float:
        _, rec = quantize(held, Code(bits, depth, a0, a1, t), compiled=compiled)
        return effective_bits(float(((rec - held) ** 2).mean()))

    best, best_bits = table.clone(), score(table)
    for r in range(rounds + damped):
        code = Code(bits, depth, a0, a1, table)
        words, _ = quantize(train, code, compiled=compiled)
        idx = table_index(windows(words, bits), a0, a1).flatten()
        x = train.flatten()
        total = torch.zeros(TABLE_SIZE, dtype=torch.float64, device=device)
        count = torch.zeros(TABLE_SIZE, dtype=torch.float64, device=device)
        total.index_add_(0, idx, x.double())
        count.index_add_(0, idx, torch.ones_like(x, dtype=torch.float64))
        # Mirror-symmetric tables: pool cell i with cell 126 - i, negated.
        total, count = total - total[mirror], count + count[mirror]
        new = torch.where(count > 0, total / count.clamp_min(1), table.double()).float()
        table = new if r < rounds else 0.5 * (table + new)
        bits_now = score(table)
        if bits_now > best_bits:
            best, best_bits = table.clone(), bits_now
    return Code(bits, depth, a0, a1, best.cpu()), best_bits
