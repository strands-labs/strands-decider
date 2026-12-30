"""A faster depthwise causal convolution for CPU inference of a Qwen3.5 torso.

Each Gated DeltaNet layer runs a short depthwise causal convolution (kernel width 4,
one filter per channel) over its q/k/v projections. Without the `causal_conv1d` CUDA
package, transformers' `causal_conv1d_fn` falls back to
`F.conv1d(..., groups=channels)`. On CPU, PyTorch runs that grouped convolution as one
`_slow_conv2d_forward` call per channel: 6,144 channels times 18 layers is 110,592 calls
per forward. Profiled on an M3 Pro, that was 2.0 of 2.7 s for a 70-token v19 question.

With width 4, the convolution is four shifted multiply-adds over the whole tensor. That
takes 8 ms for all 18 layers instead of 2,026 ms, and agrees with the reference to within
float rounding (`tests/test_cpu_kernels.py`). Linux x86 torch wheels have oneDNN, whose
grouped conv is not per channel; the multiply-adds still beat it there, by 1.1-4x per
layer (docs/inference.md).

`install()` swaps it in for CPU tensors only, the same way `mps_kernels.install()` does
for the chunk rule. Other devices still reach whatever transformers bound.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

_installed = False


def init_vml() -> None:
    """Make this process's first call into MKL's vector math library (VML) on one thread.

    torch's x86 wheels compute cos, sin, exp and others with VML, which detects the CPU on its
    first call. When that call runs on several threads, one of them can compute its whole chunk
    with a reduced-accuracy kernel (pytorch/pytorch#188792), and the process's first forward
    then differs slightly from every later one. A one-element call never starts other threads.

    torch 2.16 makes such a call itself (pytorch/pytorch#207512): remove this function once the
    torch floor in pyproject.toml is 2.16.
    """
    torch.ones(1).cos()


def causal_conv1d_cpu(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Same contract as transformers' `causal_conv1d_fn`.

    `hidden_states` is [B, C, L] and `weight` is [C, K]. Output position t is
    sum_k weight[:, k] * x[t - (K - 1) + k], with zeros before the sequence starts.
    The input is rounded to the weight dtype, as in the reference. A bf16 or fp16 weight
    accumulates in fp32 and rounds once, as F.conv1d does; separate half-precision
    multiplies and adds would each round. The activation runs in the weight dtype and the
    result is cast back to the input dtype.
    """
    from transformers.activations import ACT2FN

    seq_len = hidden_states.shape[-1]
    width = weight.shape[-1]
    acc = torch.float32 if weight.dtype in (torch.float16, torch.bfloat16) else weight.dtype
    # Channels last, [B, L, C]: the forward passes a transposed view of a [B, L, C]
    # projection and transposes the result back, so each multiply-add then runs over
    # contiguous rows. On a 3,400-token state that is 2x faster than over [B, C, L].
    x = F.pad(hidden_states.to(weight.dtype).to(acc).transpose(1, 2), (0, 0, width - 1, 0))
    w = weight.t().to(acc)
    out = x[:, width - 1 :] * w[width - 1]
    for k in range(width - 1):
        out.addcmul_(x[:, k : k + seq_len], w[k])
    if bias is not None:
        out += bias.to(acc)
    out = out.transpose(1, 2).to(weight.dtype)
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)


def install() -> bool:
    """Route CPU calls of the Qwen3.5 `causal_conv1d_fn` through the version above.

    Idempotent. Returns True if the module function was wrapped, or False if the
    Qwen3.5 model module (or that function) is not present in this transformers.
    """
    global _installed
    if _installed:
        return True
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as q
    except ImportError:
        return False
    current = getattr(q, "causal_conv1d_fn", None)
    if current is None:
        return False

    def dispatch(hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if hidden_states.device.type == "cpu":
            return causal_conv1d_cpu(hidden_states, *args, **kwargs)
        out: torch.Tensor = current(hidden_states, *args, **kwargs)
        return out

    dispatch.__wrapped__ = current  # type: ignore[attr-defined]
    q.causal_conv1d_fn = dispatch
    _installed = True
    return True
