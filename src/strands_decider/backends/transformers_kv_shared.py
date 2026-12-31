"""Gemma 4's KV-shared layers in transformers, run only on the tokens a pass reads.

The last layers of the E2B and E4B decoders (20 of E2B's 35, 18 of E4B's 42) share keys and
values. Each attends with those of the last earlier layer of its type and computes and stores none
of its own, so a token's states in those layers reach no other token, only its own final state.
The backend reads the final state at each question's last token and nowhere else, so the other
tokens' work in those layers is thrown away. That is about 70% of the multiply-adds of E2B's
linear layers, as those layers' MLPs are twice as wide, and about 42% of E4B's.

`skip_unread_tokens` hooks those layers so that, inside `reading`, they run only the tokens read
and give them the states that a pass of every token gives. A pass that reads nothing, the
state's pass before its questions, stops before them. transformers does the same for generation
(`logits_to_keep`, from 5.23), but only for the last tokens of every row and not under the
backend's masks. The 12B, 26B-A4B and 31B share no keys and values and are left as they are.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch

from .transformers_attention import StateSplit

# The model attribute that records how many layers `skip_unread_tokens` hooked.
_HOOKED = "_strands_decider_kv_shared_layers"


@dataclass
class Reads:
    """The tokens of each row that a pass reads, [rows, k] indices. `taken` says whether the
    model's KV-shared layers took them, so that its last hidden state holds those k tokens alone,
    and `stopped` whether the pass, reading none, stopped at the first KV-shared layer."""

    tokens: torch.Tensor
    taken: bool = False
    stopped: bool = False


class _NothingRead(Exception):
    """Ends a pass that reads no tokens at the model's first KV-shared layer. Every layer before
    it has given the cache its keys and values, and no later layer adds any."""


# The reads of the pass running on each thread, since passes may run on several threads at once.
_local = threading.local()


@contextlib.contextmanager
def reading(tokens: torch.Tensor) -> Iterator[Reads]:
    """Within this block, on this thread, the model's KV-shared layers, if hooked, run only
    `tokens` ([rows, k] indices) of each row. With k = 0 the pass stops before them, and the
    block ends without the model's output."""
    reads = Reads(tokens)
    _local.reads = reads
    try:
        yield reads
    except _NothingRead as stop:
        # Its traceback holds the stopped pass's frames, and with them its activations, in a
        # reference cycle that only the garbage collector frees. Memory the collector hasn't
        # freed yet stays taken on the GPU (E4B ran out on a 22 GB L4 at 16,384 tokens).
        stop.__traceback__ = None
        reads.stopped = True
    finally:
        _local.reads = None


def skip_unread_tokens(model: Any) -> int:
    """Hooks the model's KV-shared decoder layers to run only the tokens being read (`reading`),
    and returns how many layers it hooked. That is 0 for a model without KV-shared layers, or with
    a layer that computes its own keys and values after one that shares them, since that layer's
    keys would then come from the tokens read alone. A second call on the model hooks nothing."""
    if hasattr(model, _HOOKED):
        return int(getattr(model, _HOOKED))
    layers = [m for m in model.modules() if type(m).__name__.endswith("TextDecoderLayer")]
    shared = [m for m in layers if getattr(m.self_attn, "is_kv_shared_layer", False)]
    if shared and layers[-len(shared) :] != shared:
        shared = []
    for i, layer in enumerate(shared):
        layer.register_forward_pre_hook(partial(_keep_read_tokens, first=i == 0), with_kwargs=True)
    setattr(model, _HOOKED, len(shared))
    return len(shared)


def _keep_read_tokens(
    module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], *, first: bool
) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    """A KV-shared layer's inputs at the tokens read. The first such layer takes the hidden
    states, which leave it with the tokens read alone, or ends a pass that reads none. Every one
    takes its per-layer input, rotary embeddings, positions and mask at those tokens. The keys and
    values it attends with are an earlier layer's, over every token, untouched."""
    reads: Reads | None = getattr(_local, "reads", None)
    if reads is None:
        return None
    tokens = reads.tokens
    hidden, per_layer_input, *rest = args
    if first:
        if tokens.shape[1] == 0:
            raise _NothingRead
        hidden, reads.taken = _take(hidden, tokens), True
    cos, sin = kwargs["position_embeddings"]
    kwargs = {
        **kwargs,
        "position_embeddings": (_take(cos, tokens), _take(sin, tokens)),
        "attention_mask": _mask_at(kwargs.get("attention_mask")),
    }
    if isinstance(kwargs.get("position_ids"), torch.Tensor):
        kwargs["position_ids"] = _take(kwargs["position_ids"], tokens)
    if per_layer_input is not None:
        per_layer_input = _take(per_layer_input, tokens)
    return (hidden, per_layer_input, *rest), kwargs


def _take(x: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """`x` ([rows or 1, n, ...]) at each row's `tokens` ([rows, k]), as [rows, k, ...]."""
    tokens = tokens.to(x.device)
    rows, k = tokens.shape
    x = x.expand(rows, *x.shape[1:])  # one row of positions serves every row
    index = tokens.view(rows, k, *[1] * (x.dim() - 2)).expand(rows, k, *x.shape[2:])
    return x.gather(1, index)


def _mask_at(mask: torch.Tensor | StateSplit | None) -> torch.Tensor | None:
    """The mask of the queries read. Under a StateSplit (a full pass) they are the question's last
    tokens, which see every key. The backend's other masks give each row one row of key columns,
    the same for all its queries."""
    return None if isinstance(mask, StateSplit) else mask
