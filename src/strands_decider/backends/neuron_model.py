"""Gemma 4's text decoder on Trainium2 through TorchNeuron, one tensor-parallel rank per process.

`neuron.py` (the backend) starts one worker process per rank. Each loads its shard of the
checkpoint's text decoder straight from the safetensors files and runs every request as one
packed pass: the state's tokens, then each question's, under prefix_bidir. The state's queries
attend to the state's keys; each question's queries attend to the state's keys and to its own
question's keys, never another question's. The state never attends to a question, so packing
every question after one copy of the state gives each question the result it would get alone.

Every pass is padded into a bucket, so the graphs compile once per bucket: one bucket of tokens
for the state and the questions together (joint packing), or for a long state a state bucket and
a question bucket (the split pass). A joint bucket's decoder runs as graphs of `layers_per_graph`
layers, a split one's as one graph per layer type, called once per layer with its weights.

The arithmetic follows transformers' Gemma 4 (modeling_gemma4.py) in bf16, as the reference
runs on CUDA: RMSNorm in float32, attention probabilities in float32, the residual stream in
bf16. The attention scores are computed from float32 copies of q and k.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import traceback
from dataclasses import dataclass
from typing import Any

import numpy as np

PREFIX = "model.language_model."
STATE = -2  # joint packing's qid of a state token
NEG = -1.0e9  # an additive mask value: finite, so a fully masked padding row can't make a NaN


@dataclass(frozen=True)
class LayerShape:
    """One layer type's attention, as one rank holds it."""

    head_dim: int
    heads: int  # query heads, all ranks
    kv_heads: int  # key/value heads, all ranks
    k_eq_v: bool
    q_lo: int  # this rank's query heads [q_lo, q_lo + q_local)
    q_local: int
    kv_lo: int  # this rank's key/value heads [kv_lo, kv_lo + kv_local)
    kv_local: int

    @property
    def group(self) -> int:  # query heads per key/value head on this rank
        return self.q_local // self.kv_local


def layer_shape(text: Any, layer_type: str, world: int, rank: int) -> LayerShape:
    full = layer_type == "full_attention"
    # transformers 5.2x resolves a layer's head_dim and kv heads through per_layer_config.
    layer = text.per_layer_config[list(text.layer_types).index(layer_type)]
    head_dim = int(layer.head_dim)
    kv_heads = int(layer.num_key_value_heads)
    heads = text.num_attention_heads
    if world > heads and world % heads == 0:
        # More ranks than query heads (for a mixture of experts): each head on world / heads
        # ranks, which compute the same attention; o_proj is scaled by heads / world at load.
        q_local, q_lo = 1, rank % heads
    elif heads % world:
        raise ValueError(f"{heads} query heads don't split over {world} ranks")
    else:
        q_local = heads // world
        q_lo = rank * q_local
    group = heads // kv_heads
    kv_lo = q_lo // group
    kv_hi = (q_lo + q_local - 1) // group + 1
    shape = LayerShape(
        head_dim=head_dim,
        heads=heads,
        kv_heads=kv_heads,
        k_eq_v=bool(full and text.attention_k_eq_v),
        q_lo=q_lo,
        q_local=q_local,
        kv_lo=kv_lo,
        kv_local=kv_hi - kv_lo,
    )
    if shape.q_local % shape.kv_local:
        raise ValueError(f"rank {rank}: {q_local} query heads over {shape.kv_local} kv heads")
    return shape


# ------------------------------------------------------------------------------- the math


def _rms(x: Any, w: Any | None, eps: float) -> Any:
    """Gemma4RMSNorm: in float32, times the weight (no 1 + w), back to x's dtype."""
    import torch

    xf = x.float()
    y = xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    if w is not None:
        y = y * w.float()
    return y.to(x.dtype)


def _rope(x: Any, cos: Any, sin: Any) -> Any:
    """x [T, heads, hd] with cos, sin [T, hd], in x's dtype as transformers applies them."""
    import torch

    cos, sin = cos[:, None, :], sin[:, None, :]
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rot * sin


def _attend(q: Any, k: Any, v: Any, bias: Any) -> Any:
    """softmax(q k^T + bias) v for q [kv, n, hd] over k, v [kv, m, hd] and bias [n or 1, m]:
    scores and probabilities in float32, the probabilities cast to v's dtype for the product."""
    import torch

    s = torch.matmul(q.float(), k.float().transpose(-1, -2))
    p = torch.softmax(s + bias, dim=-1).to(v.dtype)
    return torch.matmul(p, v)


def _identity(x: Any) -> Any:
    return x


def host_threads(n: int) -> None:
    """Sets this process's torch threads to `n`, after one call into MKL's vector math library
    (VML) on a single thread. VML sets itself up on its first call; when that call runs on
    several OpenMP threads, about 1 process in 100 at 4 threads (1 in 10 at 12; torch 2.14, MKL
    2024.2) computes one thread's chunk at VML's reduced accuracy. A rank's first VML call is its
    rope tables' cos: that chunk's values then round to a neighbouring bf16 at ~1.5 % of its
    elements, and every pass of that backend gives different rows.

    This is pytorch/pytorch#188792, a race in oneMKL's first-call kernel dispatch (the MKL side is
    analysed in pytorch/pytorch#209450). torch 2.16 makes that first call on one thread itself
    (pytorch/pytorch#207512). The Neuron SDK's torch 2.14 doesn't, so the call here stays until
    the SDK ships torch 2.16 or later."""
    import torch

    torch.set_num_threads(1)
    torch.ones(8).cos()
    torch.set_num_threads(n)


def _lnc() -> int:
    from .neuron_moe_nki import lnc

    return lnc()


_NKI_ATTN: list[Any] = []
_NKI_MLP: list[Any] = []


def _nki_mlp() -> Any:
    """nkilib's MLP kernel (gate and up projections, GELU-tanh, down projection) wrapped for torch."""
    if not _NKI_MLP:
        from nkilib.core.mlp.mlp import mlp
        from torch_neuronx.nki_hop import wrap_nki

        _NKI_MLP.append(wrap_nki(mlp))
    return _NKI_MLP[0]


def _nki_attention() -> Any:
    """nkilib's attention_cte wrapped for torch (as torch-neuronx's own SDPA decomposition
    wraps it), launched over the physical cores of the logical NeuronCore (2 at LNC=2)."""
    if not _NKI_ATTN:
        from nkilib.core.attention.attention_cte import attention_cte
        from torch_neuronx.nki_hop import wrap_nki

        _NKI_ATTN.append(wrap_nki(attention_cte))
    return _NKI_ATTN[0]


def decoder_layer(
    h: Any,
    w_qkv: Any,
    w_o: Any,
    w_gu: Any,
    w_down: Any,
    ln_in: Any,
    ln_post_attn: Any,
    ln_pre_ff: Any,
    ln_post_ff: Any,
    q_norm: Any,
    k_norm: Any,
    scalar: Any,
    cos: Any,
    sin: Any,
    state_valid: Any,
    qid: Any,
    *moe_w: Any,
    shape: LayerShape,
    state_len: int,
    eps: float,
    reduce: Any,
    q_chunk: int = 0,
    gather: Any = None,
    nki_state: bool = False,
    top_k: int = 0,
    moe_routed_min: int = 0,
    mlp_kernel: bool = False,
) -> Any:
    """One Gemma4TextDecoderLayer over a packed prompt h [T, D] (T = state bucket + question
    bucket), on one rank's heads and MLP columns, the projection weights stored [in, out];
    `reduce` sums the row-parallel outputs.
    With `gather` (sequence parallelism), h is this rank's slice of the tokens [T / ranks, D],
    `gather` all-gathers the normed input before each projection, and `reduce` is a
    reduce-scatter back to the slice: the norms and residual adds run on 1/ranks of the tokens."""
    import torch

    sb = state_len
    hd, ql, kvl, g = shape.head_dim, shape.q_local, shape.kv_local, shape.group

    x = _rms(h, ln_in, eps)
    qkv = torch.matmul(x if gather is None else gather(x), w_qkv)
    t = qkv.shape[0]
    q = qkv[:, : ql * hd].reshape(t, ql, hd)
    k = qkv[:, ql * hd : (ql + kvl) * hd].reshape(t, kvl, hd)
    v = k if shape.k_eq_v else qkv[:, (ql + kvl) * hd :].reshape(t, kvl, hd)
    q = _rope(_rms(q, q_norm, eps), cos, sin)
    k = _rope(_rms(k, k_norm, eps), cos, sin)
    v = _rms(v, None, eps)

    # [kv, group * T, hd]: the query heads of one kv head side by side, no repeated keys.
    q = q.permute(1, 0, 2).reshape(kvl, g, t, hd)
    k = k.permute(1, 0, 2)
    v = v.permute(1, 0, 2)

    zero = torch.zeros((), dtype=torch.float32, device=h.device)
    neg = torch.full((), NEG, dtype=torch.float32, device=h.device)
    if sb == 0:
        # Joint packing: one bucket of T tokens, the state first (qid STATE), then each
        # question (qid i), then padding (-1). A token sees the state's tokens; a question's
        # token also sees its own question's. The state's tokens see only the state.
        allowed = (qid[None, :] == STATE) | ((qid[:, None] == qid[None, :]) & (qid[None, :] >= 0))
        bias = torch.where(allowed, zero, neg)  # [T, T]
        chunk = q_chunk if q_chunk and q_chunk < t else t
        outs = []
        for c in range(0, t, chunk):
            n = min(chunk, t - c)
            qc = q[:, :, c : c + n].reshape(kvl, g * n, hd)
            bc = bias[None, c : c + n].expand(g, -1, -1).reshape(g * n, t)
            outs.append(_attend(qc, k, v, bc).reshape(kvl, g, n, hd))
        attn = torch.cat(outs, dim=2).reshape(ql, t, hd).permute(1, 0, 2).reshape(t, ql * hd)
        return _mlp_half(
            h,
            attn,
            w_o,
            w_gu,
            w_down,
            ln_post_attn,
            ln_pre_ff,
            ln_post_ff,
            scalar,
            eps,
            reduce,
            gather,
            moe_w,
            top_k,
            moe_routed_min,
            mlp_kernel,
        )
    state_bias = torch.where(state_valid, zero, neg)[None, :]  # [1, Sb]
    # The question's queries see the state's real tokens and their own question's tokens.
    same = (qid[:, None] == qid[None, :]) & (qid[None, :] >= 0)
    q_bias = torch.cat(
        [state_bias.expand(qid.shape[0], sb), torch.where(same, zero, neg)], dim=1
    )  # [Pb, T]

    ks, vs = k[:, :sb], v[:, :sb]
    outs = []
    if nki_state:
        # The state's queries over the state's real keys with the NKI Library's flash kernel
        # (attention_cte, non-causal, each query's keys bounded to [0, len(state))): no
        # [Sb, Sb] score matrix in HBM.
        n_q = kvl * g
        bmin = torch.zeros(n_q, sb, 1, dtype=torch.float32, device=h.device)
        bmax = state_valid.to(torch.float32).sum().reshape(1, 1, 1).expand(n_q, sb, 1).contiguous()
        o = _nki_attention()[(_lnc(),)](
            q[:, :, :sb].reshape(n_q, sb, hd).contiguous(),
            ks.contiguous(),
            vs.contiguous(),
            scale=1.0,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            bound_min=bmin,
            bound_max=bmax,
        )
        outs.append(o.reshape(kvl, g, sb, hd))
    else:
        chunk = q_chunk if q_chunk and q_chunk < sb else sb
        for c in range(0, sb, chunk):
            n = min(chunk, sb - c)  # the state's rows only: the last chunk may be shorter
            qs = q[:, :, c : c + n].reshape(kvl, g * n, hd)
            outs.append(_attend(qs, ks, vs, state_bias).reshape(kvl, g, -1, hd))
    pq = t - sb
    chunk = q_chunk if q_chunk and q_chunk < pq else pq
    for c in range(0, pq, chunk):
        n = min(chunk, pq - c)
        qp = q[:, :, sb + c : sb + c + n].reshape(kvl, g * n, hd)
        qb = q_bias[None, c : c + n].expand(g, -1, -1).reshape(g * n, t)
        outs.append(_attend(qp, k, v, qb).reshape(kvl, g, n, hd))
    attn = torch.cat(outs, dim=2).reshape(ql, t, hd).permute(1, 0, 2).reshape(t, ql * hd)
    return _mlp_half(
        h,
        attn,
        w_o,
        w_gu,
        w_down,
        ln_post_attn,
        ln_pre_ff,
        ln_post_ff,
        scalar,
        eps,
        reduce,
        gather,
        moe_w,
        top_k,
        moe_routed_min,
        mlp_kernel,
    )


def _mlp_half(
    h: Any,
    attn: Any,
    w_o: Any,
    w_gu: Any,
    w_down: Any,
    ln_post_attn: Any,
    ln_pre_ff: Any,
    ln_post_ff: Any,
    scalar: Any,
    eps: float,
    reduce: Any,
    gather: Any = None,
    moe_w: tuple[Any, ...] = (),
    top_k: int = 0,
    moe_routed_min: int = 0,
    mlp_kernel: bool = False,
) -> Any:
    """The rest of the layer after attention: o_proj, the residual, the MLP (with the experts
    beside it when the layer has them), the layer scalar. With `mlp_kernel`, w_gu is
    [2, in, out] (gate, up) and nkilib's MLP kernel runs the MLP."""
    import torch

    h = h + _rms(reduce(torch.matmul(attn, w_o)), ln_post_attn, eps)
    if moe_w:
        h = h + _ffn_moe(
            h,
            w_gu,
            w_down,
            ln_pre_ff,
            ln_post_ff,
            moe_w,
            eps,
            reduce,
            gather,
            top_k,
            moe_routed_min,
        )
        return h * scalar
    x = _rms(h, ln_pre_ff, eps)
    xg = x if gather is None else gather(x)
    if mlp_kernel:
        from nkilib.core.utils.common_types import ActFnType, NormType

        out = _nki_mlp()[(_lnc(),)](
            xg[None],
            w_gu[0],
            w_gu[1],
            w_down,
            activation_fn=ActFnType.GELU_Tanh_Approx,
            normalization_type=NormType.NO_NORM,
            force_cte_mode=True,
        )
        m = (out[0] if isinstance(out, (list, tuple)) else out).reshape(xg.shape[0], -1)
        h = h + _rms(reduce(m), ln_post_ff, eps)
        return h * scalar
    if w_gu.dim() == 3:  # stored for the kernel, on a bucket below its threshold
        m = torch.nn.functional.gelu(torch.matmul(xg, w_gu[0]), approximate="tanh") * torch.matmul(
            xg, w_gu[1]
        )
    else:
        gu = torch.matmul(xg, w_gu)
        inter = gu.shape[-1] // 2
        m = torch.nn.functional.gelu(gu[:, :inter], approximate="tanh") * gu[:, inter:]
    h = h + _rms(reduce(torch.matmul(m, w_down)), ln_post_ff, eps)
    return h * scalar


def _ffn_moe(
    h: Any,
    w_gu: Any,
    w_down: Any,
    ln_pre_ff: Any,
    ln_post_ff: Any,
    moe_w: tuple[Any, ...],
    eps: float,
    reduce: Any,
    gather: Any,
    top_k: int,
    routed_min: int = 0,
) -> Any:
    """Gemma 4's feed-forward with a mixture of experts (enable_moe_block), as
    Gemma4TextDecoderLayer runs it: the dense MLP on pre_feedforward_layernorm(h) and, beside it,
    the experts on pre_feedforward_layernorm_2(h), routed from h itself; each branch normed
    (post_feedforward_layernorm_1 / _2), summed, then post_feedforward_layernorm.

    The dense MLP's columns and the experts are split over the ranks. Each rank routes its own
    tokens; their top-k weights and expert ids are gathered with the normed inputs, and each rank
    runs its experts on every token, weighted by the token's weight for that expert (0 when it
    isn't among the token's top k): exact, with static shapes. The local experts run as two
    matmuls: e_gu [D, n, 2I] for all of them, then each expert's activation times its weights
    and one down projection, e_down [n, I, D], that sums them. From `routed_min` tokens (on a
    NeuronCore), each local expert runs on its routed tokens only instead (neuron_moe_nki): the
    same sum without the rows whose weight is 0. One reduce(-scatter) sums both branches' outputs
    over the ranks."""
    import torch

    (r_proj, r_scale, r_pes, e_gu, e_down, ln_post_ff_1, ln_post_ff_2, ln_pre_ff_2, e_ids) = moe_w
    d = h.shape[-1]
    # Gemma4TextRouter, in float32 (transformers rounds the logits to bf16 first; a top-k near-tie
    # between bf16 logits turns over with the summation order).
    r = _rms(h.float(), None, eps) * r_scale.float() * (d**-0.5)
    probs = torch.softmax(torch.matmul(r, r_proj.float()), dim=-1)
    top_w, top_i = torch.topk(probs, k=top_k, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True)
    onehot = (top_i[..., None] == torch.arange(r_proj.shape[1], device=h.device)).to(torch.float32)
    top_w = top_w * torch.matmul(onehot, r_pes.float())  # per_expert_scale[top_i]
    # Expert ids in float32 are exact; e_ids (this rank's experts) is a tensor, not a constant,
    # so every rank runs the same compiled graph.
    route = torch.cat([top_w, top_i.to(torch.float32)], dim=-1)
    x = torch.cat([_rms(h, ln_pre_ff, eps), _rms(h, ln_pre_ff_2, eps)], dim=-1)
    if gather is not None:
        x, route = gather(x), gather(route)
    k = route.shape[1] // 2
    hit = (route[:, k:, None] == e_ids[None, None, :]).to(torch.float32)
    comb = (hit * route[:, :k, None]).sum(1)  # [T, local experts]
    x1, x2 = x[:, :d], x[:, d:]

    gu = torch.matmul(x1, w_gu)
    inter = gu.shape[-1] // 2
    m1 = torch.matmul(
        torch.nn.functional.gelu(gu[:, :inter], approximate="tanh") * gu[:, inter:], w_down
    )
    t, n, i2 = x2.shape[0], e_gu.shape[1], e_gu.shape[2]
    if routed_min and t >= routed_min:
        from .neuron_moe_nki import routed_experts

        y = routed_experts(x2, comb, e_gu, e_down).to(h.dtype)
    else:
        g = torch.matmul(x2, e_gu.reshape(d, n * i2)).reshape(t, n, i2)
        a = torch.nn.functional.gelu(g[..., : i2 // 2], approximate="tanh") * g[..., i2 // 2 :]
        a = (a * comb[:, :, None]).to(h.dtype).reshape(t, n * i2 // 2)
        y = torch.matmul(a, e_down.reshape(n * i2 // 2, d))
    out = reduce(torch.cat([m1, y], dim=-1))
    m = _rms(out[:, :d], ln_post_ff_1, eps) + _rms(out[:, d:], ln_post_ff_2, eps)
    return _rms(m, ln_post_ff, eps)


WEIGHT_NAMES = (
    "w_qkv",
    "w_o",
    "w_gu",
    "w_down",
    "ln_in",
    "ln_post_attn",
    "ln_pre_ff",
    "ln_post_ff",
    "q_norm",
    "k_norm",
    "scalar",
)
# A mixture-of-experts layer's further weights, passed after the layer's other inputs.
MOE_NAMES = (
    "r_proj",
    "r_scale",
    "r_pes",
    "e_gu",
    "e_down",
    "ln_post_ff_1",
    "ln_post_ff_2",
    "ln_pre_ff_2",
    "e_ids",
)


def decoder_block(
    h: Any,
    cos_s: Any,
    sin_s: Any,
    cos_f: Any,
    sin_f: Any,
    state_valid: Any,
    qid: Any,
    *weights: Any,
    shapes: tuple[LayerShape, ...],
    full: tuple[bool, ...],
    **kw: Any,
) -> Any:
    """Consecutive decoder layers in one graph; `weights` holds each layer's WEIGHT_NAMES (and
    MOE_NAMES for a mixture of experts)."""
    n = len(WEIGHT_NAMES)
    m = n + (len(MOE_NAMES) if kw.get("top_k") else 0)
    for i, shape in enumerate(shapes):
        c, s = (cos_f, sin_f) if full[i] else (cos_s, sin_s)
        w = weights[i * m : (i + 1) * m]
        h = decoder_layer(h, *w[:n], c, s, state_valid, qid, *w[n:], shape=shape, **kw)
    return h


def embed(
    ids: Any,
    positions: Any,
    table: Any,
    scale: Any,
    cos_s: Any,
    sin_s: Any,
    cos_f: Any,
    sin_f: Any,
    *,
    vocab_lo: int,
    reduce: Any,
) -> tuple[Any, ...]:
    """The scaled token embeddings [T, D] from this rank's vocabulary rows (summed over ranks),
    and each layer type's cos and sin at `positions`."""
    import torch

    local = ids - vocab_lo
    ok = (local >= 0) & (local < table.shape[0])
    e = torch.index_select(table, 0, torch.where(ok, local, torch.zeros_like(local)))
    e = e * ok[:, None].to(e.dtype)
    e = reduce(e) * scale
    return (
        e,
        torch.index_select(cos_s, 0, positions),
        torch.index_select(sin_s, 0, positions),
        torch.index_select(cos_f, 0, positions),
        torch.index_select(sin_f, 0, positions),
    )


def final(h: Any, rows: Any, norm: Any, *, eps: float, gather: Any = None) -> Any:
    """The final norm at the rows read, float32 [rows, D] (h gathered first under sequence
    parallelism)."""
    import torch

    if gather is not None:
        h = gather(h)
    return _rms(torch.index_select(h, 0, rows), norm, eps).float()


# ------------------------------------------------------------------------------ the weights


class Shards:
    """Reads one rank's slices of the checkpoint's tensors through safetensors' lazy slices."""

    def __init__(self, path: str):
        from safetensors import safe_open

        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            self.where = json.load(f)["weight_map"]
        self.files = {
            name: safe_open(os.path.join(path, name), framework="pt")
            for name in sorted(set(self.where.values()))
        }

    def has(self, key: str) -> bool:
        return PREFIX + key in self.where

    def get(
        self, key: str, rows: tuple[int, int] | None = None, cols: tuple[int, int] | None = None
    ) -> Any:
        sl = self.files[self.where[PREFIX + key]].get_slice(PREFIX + key)
        if rows is not None and cols is not None:
            return sl[rows[0] : rows[1], cols[0] : cols[1]]
        if rows is not None:
            return sl[rows[0] : rows[1]]
        if cols is not None:
            return sl[:, cols[0] : cols[1]]
        return sl[:]


# ------------------------------------------------------------------------------- the rank


class Rank:
    """One tensor-parallel rank: its shard on its NeuronCore and the compiled graphs."""

    def __init__(self, path: str, world: int, rank: int, opts: dict[str, Any]):
        import torch
        import transformers

        self.world, self.rank, self.opts = world, rank, opts
        self.compiled = bool(opts.get("compile", True))
        self.q_chunk = int(opts.get("q_chunk", 4096))  # query rows per attention chunk
        config = transformers.AutoConfig.from_pretrained(path)
        text = config.get_text_config()
        # Layers per compiled graph in the joint buckets: 6 (the 31B's 5 sliding + 1 full). A
        # mixture of experts on fewer than 16 ranks takes 3: two graphs (sliding x 3; sliding x 2
        # + full) reused 5 times each. On the 26B-A4B on one trn2 device 6 is 7 % slower on
        # 30-question requests (LNC=2, 4 ranks; 5 % at LNC=1, 8 ranks) and 1 is 5 % slower on
        # one-question ones. From 16 ranks 6 is faster: at its default 1 x 64 (LNC=2), JevBench
        # 1 question +8 %, 30 questions +4 %, Typed Decisions at 8 clients +5 %; at 16 ranks
        # +2-4 % (docs/inference.md, STRANDS_NEURON_LAYERS_PER_GRAPH).
        moe = bool(getattr(text, "enable_moe_block", False))
        self.per_graph = int(opts.get("layers_per_graph", (6 if world >= 16 else 3) if moe else 6))
        self.text = text
        self.eps = float(text.rms_norm_eps)
        self.layer_types = list(text.layer_types)
        self.shapes = {t: layer_shape(text, t, world, rank) for t in sorted(set(self.layer_types))}
        # opts device/dtype: "cpu"/"float32" runs this same decoder on the host, to check its
        # arithmetic against transformers' without a NeuronCore.
        if opts.get("device"):
            self.device = torch.device(opts["device"])
        else:
            self.device = torch.device("neuron", torch.neuron.current_device())
        dev = self.device
        self.on_neuron = self.device.type == "neuron"
        dtype = getattr(torch, opts.get("dtype", "bfloat16"))

        # Over several ranks the residual stream is split by tokens (sequence parallelism):
        # each projection's input is all-gathered and its output reduce-scattered.
        self.reduce: Any = _identity
        self.gather: Any = None
        if world > 1:
            import torch.distributed as dist
            import torch.distributed._functional_collectives as fc

            group: Any = dist.group.WORLD

            def scatter(x: Any) -> Any:
                return fc.reduce_scatter_tensor(x, "sum", 0, group)

            def gather(x: Any) -> Any:
                return fc.all_gather_tensor(x, 0, group)

            self.reduce, self.gather = scatter, gather
        # The split pass (long states) runs the state's attention with the NKI flash kernel.
        self.nki_state = bool(opts.get("nki_state", True)) and self.on_neuron
        # Routed experts (neuron_moe_nki) on packed prompts of at least this many tokens; 0: off.
        self.moe_routed_min = int(opts.get("moe_routed_min", 0)) if self.on_neuron else 0
        if self.moe_routed_min:
            from .neuron_moe_nki import _kernels

            _kernels()  # wrapped outside the trace (neuron_moe_nki._kernels)
        # STRANDS_NEURON_MLP_KERNEL=1: the MLP in nkilib's kernel (gate and up stored [2, in, out]).
        self.mlp_kernel = bool(opts.get("mlp_kernel", False)) and self.on_neuron
        # ...on buckets of at least this many tokens (the kernel is slower on short ones: one 159-token
        # request 61.7 -> 72.5 ms at TP2, while a 3,684-token one is 658.7 -> 622.3 ms).
        self.mlp_kernel_min = int(opts.get("mlp_kernel_min", 2048))
        sh = Shards(path)
        bf16 = dtype
        inter = text.intermediate_size
        if inter % world:
            raise ValueError(f"intermediate size {inter} doesn't split over {world} ranks")
        il = inter // world
        # A mixture of experts (enable_moe_block): the experts split over the ranks.
        self.top_k = int(text.top_k_experts) if getattr(text, "enable_moe_block", False) else 0
        # The MLP kernel is for dense layers: a mixture-of-experts layer keeps gate/up as one matrix.
        self.mlp_kernel = self.mlp_kernel and not self.top_k
        ex = (0, 0)
        if self.top_k:
            if text.num_experts % world:
                raise ValueError(f"{text.num_experts} experts don't split over {world} ranks")
            el = text.num_experts // world
            ex = (rank * el, (rank + 1) * el)
        dup = max(1, world // text.num_attention_heads)  # ranks per query head (layer_shape)
        if dup & (dup - 1):
            raise ValueError(f"{world} ranks over {text.num_attention_heads} query heads")
        self.layers = []
        for i, lt in enumerate(self.layer_types):
            s = self.shapes[lt]
            p = f"layers.{i}."
            hd = s.head_dim
            q = sh.get(p + "self_attn.q_proj.weight", rows=(s.q_lo * hd, (s.q_lo + s.q_local) * hd))
            kv = (s.kv_lo * hd, (s.kv_lo + s.kv_local) * hd)
            parts = [q, sh.get(p + "self_attn.k_proj.weight", rows=kv)]
            if not s.k_eq_v:
                parts.append(sh.get(p + "self_attn.v_proj.weight", rows=kv))
            elif sh.has(p + "self_attn.v_proj.weight"):
                raise ValueError(f"layer {i}: attention_k_eq_v but the checkpoint has a v_proj")
            gate = sh.get(p + "mlp.gate_proj.weight", rows=(rank * il, (rank + 1) * il))
            up = sh.get(p + "mlp.up_proj.weight", rows=(rank * il, (rank + 1) * il))
            w = {
                "w_qkv": torch.cat(parts, 0),
                "w_o": sh.get(
                    p + "self_attn.o_proj.weight", cols=(s.q_lo * hd, (s.q_lo + s.q_local) * hd)
                ),
                "w_gu": torch.cat([gate, up], 0),
                "w_down": sh.get(p + "mlp.down_proj.weight", cols=(rank * il, (rank + 1) * il)),
                "ln_in": sh.get(p + "input_layernorm.weight"),
                "ln_post_attn": sh.get(p + "post_attention_layernorm.weight"),
                "ln_pre_ff": sh.get(p + "pre_feedforward_layernorm.weight"),
                "ln_post_ff": sh.get(p + "post_feedforward_layernorm.weight"),
                "q_norm": sh.get(p + "self_attn.q_norm.weight"),
                "k_norm": sh.get(p + "self_attn.k_norm.weight"),
                "scalar": sh.get(p + "layer_scalar"),
            }
            # Duplicated heads' outputs sum to one head's: a power-of-two scale, exact.
            w["w_o"] = w["w_o"] / dup
            for k in ("w_qkv", "w_o", "w_gu", "w_down"):
                w[k] = w[k].t()  # [in, out]: `x @ W.t()` transposes every weight block per call
            if self.mlp_kernel:
                w["w_gu"] = torch.stack([gate.t(), up.t()])
            if self.top_k:
                w.update(
                    {
                        "r_proj": sh.get(p + "router.proj.weight").t(),  # [D, E]
                        "r_scale": sh.get(p + "router.scale"),
                        "r_pes": sh.get(p + "router.per_expert_scale"),
                        # [E, 2I, D] and [E, D, I] in the checkpoint; [D, n, 2I], [n, I, D] here.
                        "e_gu": sh.get(p + "experts.gate_up_proj", rows=ex).permute(2, 0, 1),
                        "e_down": sh.get(p + "experts.down_proj", rows=ex).transpose(1, 2),
                        "ln_post_ff_1": sh.get(p + "post_feedforward_layernorm_1.weight"),
                        "ln_post_ff_2": sh.get(p + "post_feedforward_layernorm_2.weight"),
                        "ln_pre_ff_2": sh.get(p + "pre_feedforward_layernorm_2.weight"),
                    }
                )
            layer = {k: v.to(bf16).contiguous().to(dev) for k, v in w.items()}
            if self.top_k:
                layer["e_ids"] = torch.arange(*ex, dtype=torch.float32).to(dev)
            self.layers.append(layer)
        vocab = text.vocab_size
        if vocab % world:
            raise ValueError(f"vocabulary {vocab} doesn't split over {world} ranks")
        vl = vocab // world
        self.vocab_lo = rank * vl
        self.table = (
            sh.get("embed_tokens.weight", rows=(rank * vl, (rank + 1) * vl))
            .to(bf16)
            .contiguous()
            .to(dev)
        )
        # Gemma4TextScaledWordEmbedding: sqrt(hidden) in the weights' dtype (bf16: 73.5).
        self.scale = torch.tensor(text.hidden_size**0.5, dtype=torch.float32).to(bf16).to(dev)
        self.norm = sh.get("norm.weight").to(bf16).to(dev)

        # cos and sin tables from transformers' own rotary embedding, as the reference computes
        # them (float32, then bf16), for every position a bucket can hold.
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

        rot = Gemma4TextRotaryEmbedding(text)
        n = int(opts.get("max_positions", 32768 + 4096))
        pos = torch.arange(n).view(1, -1)
        dummy = torch.zeros(1, dtype=bf16)
        tabs, host = {}, []
        for lt in ("sliding_attention", "full_attention"):
            c, s_ = rot(dummy, pos, lt)
            host += [t[0].contiguous().view(torch.uint8).numpy().tobytes() for t in (c, s_)]
            tabs[lt] = (c[0].contiguous().to(dev), s_[0].contiguous().to(dev))
        self.cos_s, self.sin_s = tabs["sliding_attention"]
        self.cos_f, self.sin_f = tabs["full_attention"]
        # The host tables' digest (stats(): the tests compare it across fresh backends).
        self.rope_md5 = hashlib.md5(b"".join(host), usedforsecurity=False).hexdigest()

        self.names = WEIGHT_NAMES + (MOE_NAMES if self.top_k else ())
        self._fns: dict[Any, Any] = {}
        self.compile_s: dict[str, float] = {}

    # The graphs, one per (kind, bucket); static ints are bound in closures.
    def _fn(self, key: tuple[Any, ...]) -> Any:
        import functools

        import torch

        if key in self._fns:
            return self._fns[key]
        kind = key[0]
        red, gat = self.reduce, self.gather
        if kind == "embed":
            f: Any = functools.partial(embed, vocab_lo=self.vocab_lo, reduce=red)
        elif kind == "final":
            f = functools.partial(final, eps=self.eps, gather=gat)
        elif kind == "block":
            _, types, sb, _pb = key
            f = functools.partial(
                decoder_block,
                shapes=tuple(self.shapes[t] for t in types),
                full=tuple(t == "full_attention" for t in types),
                state_len=sb,
                eps=self.eps,
                reduce=red,
                q_chunk=self.q_chunk,
                gather=gat,
                nki_state=self.nki_state and sb > 0,
                top_k=self.top_k,
                moe_routed_min=self.moe_routed_min,
                mlp_kernel=self.mlp_kernel and sb + _pb >= self.mlp_kernel_min,
            )
        else:
            _, lt, sb, _pb = key
            f = functools.partial(
                decoder_layer,
                shape=self.shapes[lt],
                state_len=sb,
                eps=self.eps,
                reduce=red,
                q_chunk=self.q_chunk,
                gather=gat,
                nki_state=self.nki_state and sb > 0,
                top_k=self.top_k,
                moe_routed_min=self.moe_routed_min,
                mlp_kernel=self.mlp_kernel and sb + _pb >= self.mlp_kernel_min,
            )
        if self.compiled and self.on_neuron:
            f = torch.compile(f, backend="neuron", fullgraph=True, dynamic=False)
        self._fns[key] = f
        return f

    def forward(self, batch: dict[str, np.ndarray]) -> tuple[np.ndarray | None, dict[str, float]]:
        """One packed pass; returns the final-norm rows (rank 0) and timings."""
        import torch

        dev = self.device
        sb, pb = int(batch["state_bucket"]), int(batch["question_bucket"])
        t0 = time.time()
        ids = torch.from_numpy(batch["ids"]).to(dev)
        pos = torch.from_numpy(batch["positions"]).to(dev)
        state_valid = torch.from_numpy(batch["state_valid"]).to(dev)
        qid = torch.from_numpy(batch["qid"]).to(dev)
        rows = torch.from_numpy(batch["rows"]).to(dev)
        timings: dict[str, float] = {}
        h, cs, ss, cf, sf = self._timed(
            ("embed", sb + pb),
            timings,
            ids,
            pos,
            self.table,
            self.scale,
            self.cos_s,
            self.sin_s,
            self.cos_f,
            self.sin_f,
        )
        # Block graphs for the joint (short) buckets. The split (long) buckets keep one graph per
        # layer: block graphs for every long bucket don't fit the device memory of one process.
        if self.per_graph > 1 and sb == 0:
            for a in range(0, len(self.layer_types), self.per_graph):
                types = tuple(self.layer_types[a : a + self.per_graph])
                ws = [self.layers[i][k] for i in range(a, a + len(types)) for k in self.names]
                h = self._timed(
                    ("block", types, sb, pb), timings, h, cs, ss, cf, sf, state_valid, qid, *ws
                )
        else:
            for i, lt in enumerate(self.layer_types):
                w = self.layers[i]
                c, s = (cf, sf) if lt == "full_attention" else (cs, ss)
                h = self._timed(
                    ("layer", lt, sb, pb),
                    timings,
                    h,
                    w["w_qkv"],
                    w["w_o"],
                    w["w_gu"],
                    w["w_down"],
                    w["ln_in"],
                    w["ln_post_attn"],
                    w["ln_pre_ff"],
                    w["ln_post_ff"],
                    w["q_norm"],
                    w["k_norm"],
                    w["scalar"],
                    c,
                    s,
                    state_valid,
                    qid,
                    *[w[k] for k in self.names[len(WEIGHT_NAMES) :]],
                )
        out = self._timed(("final", int(rows.shape[0]), sb + pb), timings, h, rows, self.norm)
        res = out.cpu().numpy() if self.rank == 0 else None
        if self.on_neuron:
            torch.neuron.synchronize()
        timings["forward_s"] = time.time() - t0
        return res, timings

    def _timed(self, key: tuple[Any, ...], timings: dict[str, float], *args: Any) -> Any:
        """Runs the graph for `key`, timing its first call (the compile) per bucket."""
        import torch

        name = (
            f"block{len(key[1])}/{key[2]}/{key[3]}"
            if key[0] == "block"
            else "/".join(map(str, key))
        )
        if key[0] == "embed":
            fn = self._fn(("embed",))
        elif key[0] == "final":
            fn = self._fn(("final",))
        else:
            fn = self._fn(key)
        if name in self.compile_s:
            return fn(*args)
        t = time.time()
        out = fn(*args)
        if self.on_neuron:
            torch.neuron.synchronize()
        self.compile_s[name] = time.time() - t
        timings["compile:" + name] = self.compile_s[name]
        return out


def join_group(rank: int, world: int, store: str, backend: str = "neuron") -> None:
    """Joins the ranks' process group through a file store at path `store`. The rendezvous
    then opens no socket: env:// rendezvous would start a TCP store that listens on every
    interface, whatever MASTER_ADDR says, unauthenticated, for as long as the group lives."""
    import torch.distributed as dist

    dist.init_process_group(
        backend=backend, store=dist.FileStore(store, world), rank=rank, world_size=world
    )


def worker_main(
    rank: int, world: int, store: str, path: str, opts: dict[str, Any], conn: Any
) -> None:
    """A rank's process: joins the process group (through the file store at path `store`),
    loads its shard, then answers the backend's messages on its pipe until told to stop.
    Rank 0 replies with the rows; every rank reports errors. An answer and an error carry their
    request's id."""
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world),
        LOCAL_WORLD_SIZE=str(world),
        # torch-neuronx takes the Neuron runtime's root address (NEURON_RT_ROOT_COMM_ID, unless
        # set) from MASTER_ADDR; the process group itself meets through the file store.
        MASTER_ADDR="127.0.0.1",
    )
    for k, v in (opts.get("env") or {}).items():
        os.environ[k] = str(v)
    try:
        import torch

        # 16+ ranks share the host: a few threads each, not one per core each.
        host_threads(int(opts.get("threads", 4)))
        torch._dynamo.config.cache_size_limit = 1024  # noqa: SLF001
        torch._dynamo.config.accumulated_cache_size_limit = 4096  # noqa: SLF001
        if world > 1:
            join_group(rank, world, store)
        torch.set_grad_enabled(False)
        r = Rank(path, world, rank, opts)
        conn.send(("ready", rank))
    except Exception:
        conn.send(("error", None, rank, traceback.format_exc()))  # no request yet
        return
    parent = os.getppid()
    while True:
        if not conn.poll(5):
            # The backend's process is gone (killed, or a server stopped without close()):
            # leave rather than hold the NeuronCore.
            if os.getppid() != parent:
                break
            continue
        msg = conn.recv()
        if msg[0] == "stop":
            break
        if msg[0] == "sync":
            # After a request that failed or timed out: this rank has left it, with its device work.
            try:
                if r.on_neuron:
                    torch.neuron.synchronize()
                conn.send(("synced", msg[1], rank))
            except Exception:
                conn.send(("error", msg[1], rank, traceback.format_exc()))
            continue
        if msg[0] == "stats":
            st: dict[str, Any] = {
                "rank": rank,
                "compile_s": dict(r.compile_s),
                "rope_md5": r.rope_md5,
            }
            try:
                from torch.neuron import memory as mem

                torch.neuron.synchronize()
                st["max_memory_allocated"] = int(mem.max_memory_allocated())
                st["memory_allocated"] = int(mem.memory_allocated())
                st["max_memory_reserved"] = int(mem.max_memory_reserved())
            except Exception as e:
                st["memory_error"] = repr(e)
            conn.send(("stats", msg[1], rank, st))
            continue
        if msg[0] == "profile":
            # torch.profiler with a Neuron session on rank 0 (runtime and, if asked, device
            # traces for Neuron Explorer); the other ranks run the same passes unprofiled.
            _, req, batch, outdir, modes, reps = msg
            try:
                with torch.inference_mode():
                    r.forward(batch)  # warm
                    if rank == 0:
                        from torch.profiler import ProfilerActivity, profile
                        from torch_neuronx.profiling import NeuronConfig, ProfileMode

                        os.makedirs(outdir, exist_ok=True)
                        cfg = NeuronConfig(
                            modes=[ProfileMode(m) for m in modes], profile_output_dir=outdir
                        )
                        with profile(
                            activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1],
                            experimental_config=cfg,
                        ) as prof:
                            times = [r.forward(batch)[1]["forward_s"] for _ in range(reps)]
                        prof.export_chrome_trace(os.path.join(outdir, "framework_trace.json"))
                        with open(os.path.join(outdir, "key_averages.txt"), "w") as f:
                            f.write(
                                prof.key_averages().table(
                                    sort_by="self_cpu_time_total", row_limit=40
                                )
                            )
                        conn.send(("result", req, None, {"profiled_forward_s": times}))
                    else:
                        for _ in range(reps):
                            r.forward(batch)
            except Exception:
                conn.send(("error", req, rank, traceback.format_exc()))
            continue
        if msg[0] == "forward":
            _, req, batch = msg
            try:
                with torch.inference_mode():
                    out, timings = r.forward(batch)
                if rank == 0:
                    conn.send(("result", req, out, timings))
            except Exception:
                conn.send(("error", req, rank, traceback.format_exc()))
    if world > 1:
        import torch.distributed as dist

        dist.destroy_process_group()
