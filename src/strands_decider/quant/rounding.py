"""Adaptive rounding of weight matrices to a tile quantizer, with Kronecker-factored Hessians.

The loss of replacing W [m, n] by W^ is taken as tr(D^T H_O D H_I), D = W - W^, for an
output-side Hessian H_O [m, m] and an input-side one H_I [n, n]. With H = L D L^T the block LDL
decomposition of each (L unit lower-triangular in 16 x 16 blocks), the rounding of YAQA (Tseng et
al., "Model-Preserving Adaptive Rounding", arXiv 2505.22988, Equation 6) quantizes

    W^ = Q(W + L'_O^T D L'_I + L'_O^T D + D L'_I),   L' = L - I,

one 16 x 16 tile at a time, from the last tile to the first, where D holds the error of the
tiles already quantized. A tile depends only on the tiles below it and to its right, so the
tiles of one anti-diagonal are quantized together, and the anti-diagonals of many matrices go
through the quantizer in one call (`round_many`). With H_O = I this is LDLQ (QuIP, arXiv
2307.13304), the input-side rounding that GPTQ computes; with both sides I it is nearest tiles.

`gptq` is GPTQ (Frantar et al., arXiv 2210.17323) with asymmetric min-max integer groups, the
4-bit comparison point.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

TILE = 16
# A batch of tiles [B, 256] -> (payload [B, ...] of the stored codes, values [B, 256]).
TileQuantizer = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


def damped(h: torch.Tensor, sigma: float = 1e-2) -> torch.Tensor:
    """H / mean(diag H), in float64, with `sigma` added to the diagonal."""
    h = h.double()
    h = h / h.diagonal().mean().clamp_min(1e-30)
    return h + sigma * torch.eye(h.shape[0], dtype=h.dtype, device=h.device)


def block_ldl(h: torch.Tensor, block: int = TILE, sigma: float = 1e-2) -> torch.Tensor:
    """L, unit lower-triangular in `block` x `block` blocks, with H = L D L^T (D block-diagonal)
    for H damped as `damped` does; the damping doubles until the Cholesky factor exists."""
    n = h.shape[0]
    if n % block:
        raise ValueError(f"dimension {n} is not a multiple of the block {block}")
    s = sigma
    while True:
        chol, info = torch.linalg.cholesky_ex(damped(h, s))
        if int(info) == 0 and bool(torch.isfinite(chol).all()):
            break
        s *= 2
        if s > 1e3:
            raise ValueError("the Hessian has no Cholesky factor even with heavy damping")
    k = n // block
    diag = chol.view(k, block, k, block).diagonal(dim1=0, dim2=2).permute(2, 0, 1)
    inv = torch.linalg.inv(diag)  # [k, b, b]
    unit = torch.einsum("nkb,kbc->nkc", chol.view(n, k, block), inv).reshape(n, n)
    eye = torch.eye(block, dtype=unit.dtype, device=unit.device)
    unit.view(k, block, k, block).diagonal(dim1=0, dim2=2).copy_(eye.unsqueeze(-1))
    return unit


class Rounding:
    """The rounding state of one matrix: `targets` gives the tiles of the next anti-diagonal,
    `accept` takes their quantized values, `steps` anti-diagonals in all, last first."""

    def __init__(
        self,
        w: torch.Tensor,
        h_in: torch.Tensor | None,
        h_out: torch.Tensor | None,
        *,
        sigma: float = 1e-2,
    ):
        m, n = w.shape
        if m % TILE or n % TILE:
            raise ValueError(f"a {m} x {n} matrix is not made of {TILE} x {TILE} tiles")
        self.m, self.n = m, n
        self.rows, self.cols = m // TILE, n // TILE
        self.steps = self.rows + self.cols - 1
        dev = w.device
        self.w = w.float()
        self.lo = None
        self.li = None
        if h_out is not None:
            self.lo = block_ldl(h_out.to(dev), sigma=sigma).float()
            self.lo -= torch.eye(m, device=dev)
        if h_in is not None:
            self.li = block_ldl(h_in.to(dev), sigma=sigma).float()
            self.li -= torch.eye(n, device=dev)
        self.delta = torch.zeros_like(self.w)  # W - W^ on the tiles done, 0 elsewhere
        self.z = torch.zeros_like(self.w)  # D L'_I
        self.hat = torch.empty_like(self.w)
        self.payload: torch.Tensor | None = None
        self.d = self.steps - 1
        self._ij: tuple[torch.Tensor, torch.Tensor] | None = None

    def _tiles(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(self.rows, TILE, self.cols, TILE)

    def targets(self) -> torch.Tensor:
        d, dev = self.d, self.w.device
        i = torch.arange(max(0, d - self.cols + 1), min(self.rows - 1, d) + 1, device=dev)
        j = d - i
        self._ij = (i, j)
        target = self._tiles(self.w)[i, :, j, :] + self._tiles(self.z)[i, :, j, :]
        if self.lo is not None:
            v = (self.delta + self.z).view(self.m, self.cols, TILE)[:, j, :]  # [m, B, 16]
            lo_i = self.lo.view(self.m, self.rows, TILE)[:, i, :]  # [m, B, 16]
            target = target + torch.einsum("abk,abl->bkl", lo_i, v)
        return target.reshape(-1, TILE * TILE)

    def accept(self, code: torch.Tensor, values: torch.Tensor) -> None:
        assert self._ij is not None
        i, j = self._ij
        if self.payload is None:
            shape = (self.rows, self.cols, *code.shape[1:])
            self.payload = torch.zeros(shape, dtype=code.dtype, device=code.device)
        self.payload[i, j] = code
        vals = values.view(-1, TILE, TILE)
        err = self._tiles(self.w)[i, :, j, :] - vals
        self._tiles(self.hat)[i, :, j, :] = vals
        self._tiles(self.delta)[i, :, j, :] = err
        if self.li is not None:
            # Row block i of D L'_I gains this tile's error times row block j of L'_I.
            zr = self.z.view(self.rows, TILE, self.n)
            zr[i] += torch.bmm(err, self.li.view(self.cols, TILE, self.n)[j])
        self.d -= 1
        self._ij = None

    def release(self) -> None:
        """Drop everything but the payload and W^."""
        self.lo = self.li = None
        self.delta = self.z = self.w = torch.empty(0)


def round_many(roundings: Sequence[Rounding], quantizer: TileQuantizer) -> None:
    """Run every rounding to the end, the next anti-diagonal of each active matrix quantized in
    one quantizer call per step."""
    while active := [r for r in roundings if r.d >= 0]:
        tiles = [r.targets() for r in active]
        code, values = quantizer(torch.cat(tiles))
        k = 0
        for r, t in zip(active, tiles, strict=True):
            r.accept(code[k : k + len(t)], values[k : k + len(t)])
            k += len(t)


def two_sided(
    w: torch.Tensor,
    quantizer: TileQuantizer,
    h_in: torch.Tensor | None,
    h_out: torch.Tensor | None,
    *,
    sigma: float = 1e-2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Round one matrix W [m, n]: (payload [m/16, n/16, ...], W^)."""
    r = Rounding(w, h_in, h_out, sigma=sigma)
    round_many([r], quantizer)
    assert r.payload is not None
    return r.payload, r.hat


def proxy_loss(delta: torch.Tensor, h_in: torch.Tensor | None, h_out: torch.Tensor | None) -> float:
    """tr(D^T H_O D H_I), with an identity for a missing side."""
    d = delta.double()
    left = d if h_out is None else h_out.double().to(d.device) @ d
    right = d if h_in is None else d @ h_in.double().to(d.device)
    return float((left * right).sum())


def gptq(
    w: torch.Tensor,
    h: torch.Tensor,
    *,
    bits: int = 4,
    group: int = 128,
    block: int = 128,
    damp: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPTQ with asymmetric min-max integer groups of `group` input columns, in column order,
    for H = X^T X, refused if it holds no statistics (all zero, or not finite: every weight
    would round to 0 or to nothing). Returns (codes [m, n] uint8, scales [m, n/group],
    zeros [m, n/group], W^)."""
    m, n = w.shape
    if n % group or block % group:
        raise ValueError(
            f"{n} columns do not split into groups of {group} within blocks of {block}"
        )
    w = w.float().clone()
    h = h.double().to(w.device).clone()
    dead = h.diagonal() == 0
    if bool(dead.all()) or not bool(torch.isfinite(h).all()):
        raise ValueError("the input Hessian is all zero or not finite: no inputs were collected")
    h[dead, dead] = 1
    w[:, dead] = 0
    h += damp * h.diagonal().mean() * torch.eye(n, dtype=h.dtype, device=h.device)
    hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    hinv = hinv.float()
    qmax = (1 << bits) - 1
    codes = torch.zeros(m, n, dtype=torch.uint8, device=w.device)
    scales = torch.zeros(m, n // group, device=w.device)
    zeros = torch.zeros(m, n // group, device=w.device)
    hat = torch.zeros_like(w)
    for b0 in range(0, n, block):
        b1 = min(b0 + block, n)
        w1 = w[:, b0:b1].clone()
        err1 = torch.zeros_like(w1)
        hinv1 = hinv[b0:b1, b0:b1]
        for c in range(b1 - b0):
            col = b0 + c
            if col % group == 0:
                g = w1[:, c : c + group]
                lo, hi = g.min(dim=1).values.clamp(max=0), g.max(dim=1).values.clamp(min=0)
                scale = ((hi - lo) / qmax).clamp_min(1e-12)
                scales[:, col // group], zeros[:, col // group] = scale, torch.round(-lo / scale)
            scale, zero = scales[:, col // group], zeros[:, col // group]
            x = w1[:, c]
            q = torch.clamp(torch.round(x / scale) + zero, 0, qmax)
            v = scale * (q - zero)
            codes[:, col], hat[:, col] = q.to(torch.uint8), v
            e = (x - v) / hinv1[c, c]
            w1[:, c:] -= e.unsqueeze(1) * hinv1[c, c:].unsqueeze(0)
            err1[:, c] = e
        w[:, b1:] -= err1 @ hinv[b0:b1, b1:]
    return codes, scales, zeros, hat
