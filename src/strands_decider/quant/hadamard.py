"""The Random Hadamard Transform: x -> H_n diag(s) x for a random sign vector s, with H_n the
orthonormal Hadamard matrix of order n. After it, the entries of a weight matrix are close to
i.i.d. Gaussian, the source CPTC's tables are built for (incoherence processing, arXiv 2402.04396).

H_n is built as H_m (x) H_{2**k}, with m one of 1, 12 or 20 (the Paley constructions for the
primes 11 and 19), so n may be any power of two times 1, 12 or 20: Gemma 4 E4B's widths 2560 and
10240 are 20 x 128 and 20 x 512. The power-of-two factor runs as a fast Walsh-Hadamard transform.
"""

from __future__ import annotations

import functools
import math

import torch

_PALEY_PRIMES = {12: 11, 20: 19}


@functools.cache
def _paley(m: int) -> torch.Tensor:
    """The Paley type-I Hadamard matrix of order m = p + 1 (p prime, p = 3 mod 4), unnormalized."""
    p = _PALEY_PRIMES[m]
    squares = {(i * i) % p for i in range(1, p)}
    chi = torch.tensor([0] + [1 if i in squares else -1 for i in range(1, p)], dtype=torch.float64)
    jac = torch.stack([torch.roll(chi, j) for j in range(p)])  # Q[i, j] = chi(j - i)
    s = torch.zeros(m, m, dtype=torch.float64)
    s[0, 1:] = 1
    s[1:, 0] = -1
    s[1:, 1:] = jac
    h = s + torch.eye(m, dtype=torch.float64)
    assert torch.equal(h @ h.T, m * torch.eye(m, dtype=torch.float64)), m
    return h


def split(n: int) -> tuple[int, int]:
    """(m, 2**k) with n = m * 2**k and m in {1, 12, 20}; ValueError when there is none."""
    for m in (1, 12, 20):
        if n % m == 0 and (n // m) & (n // m - 1) == 0 and n // m >= 1:
            return m, n // m
    raise ValueError(
        f"no Hadamard matrix here for dimension {n} (a power of two times 1, 12 or 20)"
    )


def _fwht(x: torch.Tensor) -> torch.Tensor:
    """The unnormalized Walsh-Hadamard transform over the last dimension (a power of two)."""
    n = x.shape[-1]
    shape = x.shape
    h = 1
    while h < n:
        x = x.reshape(*shape[:-1], n // (2 * h), 2, h)
        a, b = x[..., 0, :], x[..., 1, :]
        x = torch.stack((a + b, a - b), dim=-2)
        h *= 2
    return x.reshape(shape)


def hadamard(x: torch.Tensor, transpose: bool = False) -> torch.Tensor:
    """x @ H_n.T over the last dimension (H_n x for each row x), or x @ H_n with `transpose`."""
    n = x.shape[-1]
    m, p = split(n)
    y = _fwht(x.reshape(*x.shape[:-1], m, p))  # the power-of-two factor, symmetric
    if m > 1:
        h = _paley(m).to(x.device, x.dtype)
        y = torch.einsum("ij,...jp->...ip", h.T if transpose else h, y)
    return y.reshape(x.shape) / math.sqrt(n)


def matrix(n: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """H_n itself, orthonormal (for tests and small dimensions)."""
    return hadamard(torch.eye(n, dtype=dtype)).T


def signs(n: int, generator: torch.Generator) -> torch.Tensor:
    """A random +-1 vector of length n."""
    return torch.randint(0, 2, (n,), generator=generator).float() * 2 - 1


def rotate(w: torch.Tensor, s_out: torch.Tensor, s_in: torch.Tensor) -> torch.Tensor:
    """W~ = U W V^T for W [m, n], U = H_m diag(s_out), V = H_n diag(s_in)."""
    w = hadamard(w * s_in)  # rows times V^T: W diag(s_in) H_n^T
    return hadamard((w * s_out[:, None]).T).T  # U applied on the left


def unrotate(w: torch.Tensor, s_out: torch.Tensor, s_in: torch.Tensor) -> torch.Tensor:
    """W = U^T W~ V, the inverse of `rotate`."""
    w = hadamard(w.T, transpose=True).T * s_out[:, None]  # diag(s_out) H_m^T W~
    return hadamard(w, transpose=True) * s_in  # ... H_n diag(s_in)


def rotate_hessian(h: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """R H R^T for R = H_n diag(s): the Hessian of a side after `rotate`."""
    h = hadamard(h * s)  # H diag(s) H_n^T
    return hadamard((h * s[:, None]).T).T
