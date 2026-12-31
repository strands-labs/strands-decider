"""The model: a pretrained LLM torso with its LM head removed, plus a pointer readout
(or, opt-in, a token readout; see TokenReadoutHead).

    input -> [LLM torso] -> hidden states -> [PointerHead] -> one logit per option

The pointer head, the v19 readout, scores option k from the hidden state of option k's
own last token, so the option count is unbounded; see PointerHead. Logits past N, the
number of options this question declared, are masked before the softmax, and one
mechanism serves all three primitives; see schema.py.

Why last-token pooling on a causal model rather than a BERT-style [CLS]: the torso
is a decoder, so only the final position has attended to the whole prompt. Keeping
attention causal means the pretrained weights are used exactly as they were trained,
which matters a great deal when the adaptation is a rank-16 LoRA adapter.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModel, AutoTokenizer

from . import expert_lora, prefix_split_attention, quant
from .core import CODE_TOKEN_IDS, MAX_CODES, DecisionConfig, load_readout

# Large negative rather than -inf: keeps softmax finite under autocast/bf16, where
# -inf can produce NaNs if an entire row is masked by a malformed batch.
MASK_VALUE = -1e4
# Gemma 4 model types -> the multimodal class whose loader maps the text decoder's weights.
GEMMA4_CLASSES = {
    "gemma4": "Gemma4ForConditionalGeneration",
    "gemma4_unified": "Gemma4UnifiedForConditionalGeneration",
}


def serving_attn_implementation(torso_cfg: Any) -> str | None:
    """The attention a loaded checkpoint is served with when the caller names none.

    Gemma 4 E2B (one key/value head): torch 2.7's CUDA SDPA returns wrong attention for a forward
    over a KV cache with 64k+1 query tokens, which the shared-prefix path in infer.py runs (g27,
    research/g27/READING-g27.md: a yes/no answer 0.726 against 0.860; relative error up to 0.68).
    HF's eager attention is exact there. Every other torso keeps the default.
    """
    if not str(getattr(torso_cfg, "model_type", "")).startswith("gemma4"):
        return None
    try:  # 12B / 26B-A4B configs hold the head counts per layer and refuse the global read
        kv_heads = torso_cfg.num_key_value_heads
    except Exception:
        return None
    return "eager" if kv_heads == 1 else None


@dataclass
class StrandsDeciderConfig:
    base_model: str = "Qwen/Qwen3-1.7B-Base"
    # Hub revision of base_model the adapter was trained on. None loads the repo's default branch;
    # `load` falls back to the checkpoint's provenance.json.
    base_revision: str | None = None
    head_dropout: float = 0.0
    # 3072 covers every JevBench long_policy item whole. Measured: 1024 -> 3072 moved
    # long_policy 0.263 -> 0.368 and changed nothing else; 3072 -> 4096 changed nothing
    # at all, so this is where the context curve goes flat.
    max_length: int = 3072
    torch_dtype: str = "bfloat16"
    # "pointer" (PointerHead, the default) or "token_readout" (TokenReadoutHead, opt-in).
    # Written into every export's JSON: older strands-decider versions default a missing
    # head_type to "slot" and crash loading a pointer export, and out-of-tree readers may
    # parse this field directly.
    head_type: str = "pointer"
    pointer_dim: int = 256
    # Token readout only: the attention, "causal" (the torso's own) or "prefix_bidir"
    # (prefix_bidir_masks). Its prompt is always strands-chat (core.render).
    attention_mode: str = "causal"
    # Micro-batches of at least this many padded tokens run prefix_bidir as two unmasked SDPA
    # calls per row instead of one masked call (prefix_split_attention); 0 = always masked.
    # The v2 recipe uses 1024.
    attn_split: int = 0
    # Token readout only: the cap on its logits, cap * tanh(x / cap) (0.0: none). Recorded from
    # the base model's final_logit_softcapping when training starts, then read from here, so a
    # checkpoint keeps the cap it trained with whatever the base model's config says later.
    readout_softcap: float | None = None
    # Populated after `python -m training.evaluate calibrate` runs; 1.0 is a no-op. `temperature` is the
    # fallback; `temperature_by_kind` overrides it per primitive where fitted.
    # One global scalar cannot serve all three: noul/choice/score sit at very
    # different accuracies, so a temperature good for one over-softens another.
    temperature: float = 1.0
    temperature_by_kind: dict[str, float] = field(default_factory=dict)
    # Mirrors the training-time collator setting. Inference needs it to correct the
    # variance floor that smoothing imposes on score confidence (see schema.py).
    ordinal_smoothing: float = 0.0
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    # LoRA on every routed expert of a mixture-of-experts torso (Gemma 4 26B-A4B): one adapter
    # of rank expert_lora_r per expert on its fused gate_up and down projections, router frozen
    # (expert_lora.py). expert_lora_alpha None is lora_alpha. Off by default.
    expert_lora: bool = False
    expert_lora_r: int = 8
    expert_lora_alpha: int | None = None
    # Start every prompt with the tokenizer's BOS token even when its own post-processor
    # adds none (ensure_bos). gemma-4-E2B-it's tokenizer leaves BOS to its chat template,
    # and without it the frozen -it torso reads JevBench at chance (73/231, against 135
    # with it). Off by default, so earlier checkpoints load and retrain unchanged.
    force_bos: bool = False
    # Keep a torso's per-layer embedding table in host memory (HostEmbedding). Gemma 4
    # E2B's is 262,144 x 8,960 (2.35B parameters, 4.4 GiB in bf16), read by token lookup
    # only and never trained, so moving it off the GPU frees that memory at no measured
    # cost in speed. Off by default; a torso without such a table ignores it.
    host_embeddings: bool = False

    def __post_init__(self) -> None:
        readout = self.head_type == "token_readout"
        if self.attention_mode not in (("causal", "prefix_bidir") if readout else ("causal",)):
            raise ValueError(f"attention_mode {self.attention_mode!r} with head {self.head_type!r}")
        if self.expert_lora and not (readout and self.use_lora):
            raise ValueError("expert_lora goes with head_type token_readout and use_lora")

    def to_json(self) -> str:
        d = asdict(self)
        # A pointer config's JSON stays the one earlier versions wrote and read.
        for key, default in (
            ("attention_mode", "causal"),
            ("attn_split", 0),
            ("readout_softcap", None),
            ("expert_lora", False),
            ("expert_lora_r", 8),
            ("expert_lora_alpha", None),
        ):
            if d[key] == default:
                del d[key]
        return json.dumps(d, indent=2)

    @classmethod
    def from_json(cls, path: str) -> StrandsDeciderConfig:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        # Written, empty, by the research builds the Gemma 4 releases were trained with: the
        # torso matrices a full-weight optimizer trained. Empty means LoRA, as here.
        if d.pop("full_weight_targets", []):
            raise ValueError(
                f"{path}: full_weight_targets is set; this version loads LoRA checkpoints only"
            )
        # Released checkpoints carry head_type="pointer" explicitly. A slot-era checkpoint
        # would set it to "slot": fail cleanly rather than silently loading as pointer.
        head_type = d.get("head_type")
        if head_type is not None and head_type not in HEAD_TYPES:
            raise ValueError(
                f"{path}: head_type={head_type!r}; this version loads "
                "pointer-head and token-readout-head checkpoints only"
            )
        # Drop any key the current dataclass does not know (e.g. legacy head_type="pointer",
        # num_slots, head_hidden, head_init, kl_frozen_weight on a released config).
        allowed = set(cls.__dataclass_fields__)
        d = {k: v for k, v in d.items() if k in allowed}
        return cls(**d)


class HostEmbedding(nn.Module):
    """A frozen embedding table kept in host memory whatever device the model moves to.

    Token ids go to the CPU for the lookup and the rows come back to the ids' device.
    `.to(device)` / `.cuda()` leave the table where it is; a dtype cast (`.float()` for
    CPU serving) is applied, on the CPU. The wrapped module's own forward runs, so any
    scaling it applies (Gemma's scaled embeddings) is kept. Never trained.
    """

    def __init__(self, inner: nn.Embedding):
        super().__init__()
        self.inner: nn.Embedding = inner.to("cpu").requires_grad_(False)
        self._pin()

    def _pin(self) -> None:
        if torch.cuda.is_available() and not self.inner.weight.is_pinned():
            self.inner.weight.data = self.inner.weight.data.pin_memory()

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> HostEmbedding:
        # Probe the conversion on an empty tensor: keep any dtype change, drop the move.
        w = self.inner.weight
        target = fn(torch.empty(0, dtype=w.dtype))
        if target.dtype != w.dtype:
            w.data = w.data.to(target.dtype)
            self._pin()
        return self

    @property
    def weight(self) -> torch.Tensor:
        return self.inner.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        rows: torch.Tensor = self.inner(input_ids.to("cpu"))
        if input_ids.device.type == "cpu":
            return rows
        if torch.cuda.is_available():
            rows = rows.pin_memory()
        return rows.to(input_ids.device, non_blocking=True)


def ensure_bos(tok: Any) -> Any:
    """Make a fast tokenizer prepend its BOS token whenever special tokens are added.

    gemma-4-E2B-it's tokenizer adds none (its chat template writes `<bos>`), while the
    base model's adds it; Gemma reads text without it badly. Replacing the post-processor
    keeps `add_special_tokens=False` BOS-free, so a cached prefix's suffixes stay as they
    were, and it is saved with the tokenizer. A tokenizer that already adds BOS, or has
    none, is left alone.
    """
    bos, bos_id = tok.bos_token, tok.bos_token_id
    if bos is None or bos_id is None:
        return tok
    ids = tok("x")["input_ids"]
    if ids and ids[0] == bos_id:
        return tok
    from tokenizers import processors

    tok.backend_tokenizer.post_processor = processors.TemplateProcessing(
        single=f"{bos} $A", pair=f"{bos} $A $B", special_tokens=[(bos, bos_id)]
    )
    if tok("x")["input_ids"][0] != bos_id:
        raise RuntimeError("ensure_bos: the tokenizer still adds no BOS")
    return tok


class PointerHead(nn.Module):
    """Scores option k from option k's own hidden state, not from a fixed slot.

    A single attention score: query from the `<answer>` position, key from the last
    token of each option's line -- the token that has just read that option under
    causal attention. So an option's logit depends on what it *says*, and there is no
    per-slot parameter for a positional bias to live in.

    Three consequences. The option count is unbounded rather than capped at a fixed
    slot count. Genericity is structural instead of something option shuffling has to
    beat into a positional head. And the parameter count does not grow with K.

    Measured on frozen v6 features, against the slot head refitted on the same rows:
    +0.063 overall at dp=256 and +0.058 at dp=16, where dp=16 is 70k parameters
    against the linear slot head's 53k. A 2.1M-parameter MLP slot head reaches only
    +0.032, so the gain is the addressing rather than capacity.

    The LayerNorm is not in the reference implementation but is in ours, because our
    torso's hidden states are not scaled for a bare dot product -- without it the loss
    leaves the range cross-entropy over K options can occupy at all.
    """

    def __init__(self, hidden_size: int, dim: int = 256, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.q = nn.Linear(hidden_size, dim)
        self.k = nn.Linear(hidden_size, dim)
        self.scale = dim**-0.5

    def forward(self, decide: torch.Tensor, options: torch.Tensor) -> torch.Tensor:
        """decide [B, d], options [B, K, d] -> logits [B, K]."""
        d = self.q(self.dropout(self.norm(decide))).unsqueeze(-1)  # [B, dim, 1]
        o = self.k(self.dropout(self.norm(options)))  # [B, K, dim]
        return (o @ d).squeeze(-1) * self.scale


class TokenReadoutHead(nn.Module):
    """The 255-code readout of strands_decider.core: Linear(hidden, 255), no bias, read at
    the last prompt token.

    Row k scores the option listed under code k (core.CODES); the row is seeded from the LM
    head's row of that code's token (lm_head_rows), so the untrained readout gives
    the base model's own distribution over the codes. A torso whose LM head caps its logits
    (Gemma 4: final_logit_softcapping) has these capped the same way: cap * tanh(x / cap). The
    cap is StrandsDeciderConfig.readout_softcap, saved with the checkpoint.
    """

    def __init__(self, hidden_size: int, dropout: float = 0.0, softcap: float | None = None):
        super().__init__()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.proj = nn.Linear(hidden_size, MAX_CODES, bias=False)
        self.softcap = softcap

    def forward(self, decide: torch.Tensor, n_options: int) -> torch.Tensor:
        """decide [B, d] -> logits [B, n_options]; masked_log_softmax masks each row's rest."""
        # float32 from here on: under bf16 autocast the product comes back in bf16, and the
        # runtimes cap, scale and normalise in float32 (core/readout.py).
        logits: torch.Tensor = self.proj(self.dropout(decide.to(self.proj.weight.dtype))).float()
        if self.softcap:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits[:, :n_options]


HEAD_TYPES = ("pointer", "token_readout")


def build_head(config: StrandsDeciderConfig, hidden_size: int) -> nn.Module:
    """The readout `config.head_type` names, in fp32.

    The head trains in fp32 even when the torso is bf16: it is tiny, and a
    low-precision classifier is a needless source of calibration error.
    """
    head: nn.Module
    if config.head_type == "token_readout":
        if config.readout_softcap is None:
            raise ValueError("a token readout config needs readout_softcap (0.0 for no cap)")
        head = TokenReadoutHead(
            hidden_size, dropout=config.head_dropout, softcap=config.readout_softcap or None
        )
    else:
        head = PointerHead(hidden_size, dim=config.pointer_dim, dropout=config.head_dropout)
    return head.to(torch.float32)


def logit_softcap(torso: nn.Module) -> float | None:
    """The cap a torso's LM head puts on its logits (Gemma: final_logit_softcapping), or None."""
    cap = getattr(getattr(torso, "config", None), "final_logit_softcapping", None)
    return float(cap) if cap else None


def lm_head_rows(config: StrandsDeciderConfig, torso: nn.Module, ids: list[int]) -> torch.Tensor:
    """The base model's LM head rows for token `ids` [len(ids), hidden]: the torso's input
    embeddings when the base ties them (Qwen3.5-2B, Gemma 4 E2B), else the base
    checkpoint's lm_head.weight, read from its safetensors."""
    base = AutoConfig.from_pretrained(config.base_model, revision=config.base_revision)
    index = torch.tensor(ids, dtype=torch.long)
    if getattr(base, "tie_word_embeddings", True):
        weight = torso.get_input_embeddings().weight.detach()
        return weight[index.to(weight.device)].float().cpu()
    local = config.base_model
    if not os.path.isdir(local):
        local = snapshot_download(local, revision=config.base_revision)
    for name in sorted(f for f in os.listdir(local) if f.endswith(".safetensors")):
        with safe_open(os.path.join(local, name), framework="pt") as fh:
            for key in fh.keys():
                if key.endswith("lm_head.weight"):
                    return fh.get_tensor(key)[index].float()
    raise ValueError(f"{config.base_model}: no lm_head.weight, and its embeddings are not tied")


def prefix_bidir_masks(
    torso_config: Any, attention_mask: torch.Tensor, prefix_end: torch.Tensor, dtype: torch.dtype
) -> dict[str, torch.Tensor]:
    """The decoder's masks, per layer type, for attention_mode "prefix_bidir" on right-padded rows.

    Each row splits at prefix_end, its first question token. A state token attends to the
    whole state, both ways, and never to the question; a question token attends to the state
    and to its own question, both ways. Full-attention layers take this mask. So do
    sliding-window layers, without their window: under prefix_bidir no layer is cut to its
    window, as the v2 recipe trains (Gemma 4: 512 tokens on E2B and E4B, 1,024 on 12B).
    Linear-attention layers (Qwen3.5) keep the padding mask and stay causal. Any other layer
    type is refused.
    """
    impl = getattr(torso_config, "_attn_implementation", None) or "sdpa"
    # "prefix_split" (prefix_split_attention, attn_split) takes the boolean mask SDPA takes:
    # it hands batches under its minimum length to SDPA unchanged.
    if impl not in ("sdpa", "eager", "prefix_split"):
        raise ValueError(f"attention_mode prefix_bidir needs sdpa or eager attention, not {impl}")
    pos = torch.arange(attention_mask.size(1), device=attention_mask.device)
    in_state = pos[None, :] < prefix_end.to(pos.device)[:, None]  # [B, L]
    # [B, query, key]: a state query sees the state's keys, a question query every real key.
    sees = torch.where(in_state[:, :, None], in_state[:, None, :], True)
    allowed = (sees & attention_mask.bool()[:, None, :])[:, None]  # [B, 1, L, L]
    mask = allowed
    if impl == "eager":  # an additive mask
        mask = torch.zeros(allowed.shape, dtype=dtype, device=allowed.device)
        mask = mask.masked_fill(~allowed, torch.finfo(dtype).min)
    types = set(getattr(torso_config, "layer_types", None) or ["full_attention"])
    unknown = types - {"full_attention", "sliding_attention", "linear_attention"}
    if unknown:
        raise ValueError(f"attention_mode prefix_bidir does not know layer types {sorted(unknown)}")
    return {t: attention_mask if t == "linear_attention" else mask for t in types}


def serving_attn_override(
    config: StrandsDeciderConfig, torso_cfg: Any, trainable: bool, attn_implementation: str | None
) -> str | None:
    """The attention a loaded checkpoint must be switched to, or None to keep what it has.

    Serving only: training keeps the attention `from_pretrained_base` gives it, and a caller
    that names one is obeyed. A token readout is never switched: this repository's engines
    refuse to serve one (`refuse_token_readout`), so the override would only slow its
    evaluation down with a dense additive mask over the whole batch.
    """
    if trainable or attn_implementation is not None or config.head_type == "token_readout":
        return None
    return serving_attn_implementation(torso_cfg)


def refuse_token_readout(config: StrandsDeciderConfig) -> None:
    """The serving engines in this repository serve the pointer head only."""
    if getattr(config, "head_type", "pointer") == "token_readout":  # test stubs carry none
        raise ValueError(
            "a token_readout checkpoint is served by a separate inference stack; "
            "not supported by this engine"
        )


def gather_options(hidden: torch.Tensor, opt_idx: torch.Tensor) -> torch.Tensor:
    """hidden [B, L, d] + opt_idx [B, K] -> [B, K, d].

    Padded entries are -1; they are clamped to 0 here and carry arbitrary values, which
    is safe because `masked_log_softmax` drops every slot past the row's option count.
    """
    idx = opt_idx.clamp_min(0).unsqueeze(-1).expand(-1, -1, hidden.size(-1))
    return hidden.gather(1, idx)


def pool_last_token(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Gather the hidden state at each sequence's final unmasked position.

    Works for right-padded batches. `attention_mask` may be longer than
    `hidden_states` when a shared prefix cache supplies earlier positions; in that
    case we index relative to the tail that was actually forwarded.
    """
    seq_len = hidden_states.size(1)
    tail_mask = attention_mask[:, -seq_len:]
    lengths = tail_mask.sum(dim=1)
    if (lengths == 0).any():
        raise ValueError("every sequence must have at least one unmasked token in the tail")
    idx = (lengths - 1).to(torch.long)
    gather_idx = idx.view(-1, 1, 1).expand(-1, 1, hidden_states.size(-1))
    return hidden_states.gather(1, gather_idx).squeeze(1)


def masked_log_softmax(logits: torch.Tensor, n_slots: torch.Tensor) -> torch.Tensor:
    """Log-softmax over each row's first `n_slots[i]` entries; masked slots -> -inf.

    Masking (rather than always using all K) is what lets one head serve a 2-option
    noul and a 10-level score without the unused slots stealing probability mass.
    """
    k = logits.size(-1)
    ar = torch.arange(k, device=logits.device).unsqueeze(0)
    valid = ar < n_slots.unsqueeze(1)
    masked = logits.masked_fill(~valid, MASK_VALUE)
    log_probs = F.log_softmax(masked.float(), dim=-1)
    return log_probs.masked_fill(~valid, float("-inf"))


def apply_temperature(logits: torch.Tensor, temperature: Any) -> torch.Tensor:
    """Divide logits by a scalar, or by a per-row tensor of temperatures.

    A per-row tensor is what lets one batch mix primitives while each gets its own
    fitted temperature -- necessary because a single request may carry a noul, a
    choice and a score together.
    """
    if temperature is None:
        return logits
    if isinstance(temperature, torch.Tensor):
        t = temperature.to(logits.device, logits.dtype).clamp_min(1e-6)
        return logits / t.view(-1, 1)
    if temperature == 1.0:
        return logits
    return logits / float(temperature)


class StrandsDeciderModel(nn.Module):
    """LLM torso + readout head. The LM output head is never loaded."""

    def __init__(self, config: StrandsDeciderConfig, torso: nn.Module, tokenizer: Any):
        super().__init__()
        self.config = config
        self.torso = torso
        self.tokenizer = tokenizer
        if config.head_type == "token_readout" and config.readout_softcap is None:
            config.readout_softcap = logit_softcap(torso) or 0.0
        self.head = build_head(config, self.hidden_size(torso))

    @staticmethod
    def hidden_size(torso: nn.Module) -> int:
        cfg = getattr(torso, "config", None)
        for attr in ("hidden_size", "n_embd", "d_model"):
            if cfg is not None and getattr(cfg, attr, None):
                return int(getattr(cfg, attr))
        raise ValueError("could not determine hidden size from torso config")

    @classmethod
    def from_pretrained_base(
        cls,
        config: StrandsDeciderConfig,
        *,
        device_map: str | None = None,
        attn_implementation: str | None = None,
        reads_quant: bool = False,
    ) -> StrandsDeciderModel:
        """Load the base model's torso (AutoModel, so no LM head) and attach LoRA. A base with a
        `quant/` folder is refused, unless the caller installs those layers (`reads_quant`)."""
        if not reads_quant:
            quant.refuse_unread(config.base_model, "training", config.base_revision)
        tok = AutoTokenizer.from_pretrained(config.base_model, revision=config.base_revision)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if config.force_bos:
            ensure_bos(tok)

        torso = cls._load_torso(config, device_map, attn_implementation)
        model = cls(config, torso, tok)
        if config.head_type == "token_readout":
            assert isinstance(model.head, TokenReadoutHead)
            # At Gemma 4's code ids: the prompt lists each option under one of its code tokens.
            model.head.proj.weight.data.copy_(lm_head_rows(config, torso, list(CODE_TOKEN_IDS)))
        if config.use_lora:
            model.attach_lora()
        return model

    def set_readout(self, checkpoint: str) -> None:
        """Set the token readout to the one of model checkpoint `checkpoint`, a directory
        (training.export_v2, a released v2 model)."""
        assert isinstance(self.head, TokenReadoutHead)
        self.head.proj.weight.data.copy_(torch.tensor(load_readout(checkpoint)))

    def attach_expert_lora(self) -> None:
        c = self.config
        alpha = c.lora_alpha if c.expert_lora_alpha is None else c.expert_lora_alpha
        expert_lora.attach(self.torso, c.expert_lora_r, alpha, c.lora_dropout)

    @staticmethod
    def _load_torso(
        config: StrandsDeciderConfig,
        device_map: str | None,
        attn_implementation: str | None,
    ) -> nn.Module:
        kwargs: dict[str, Any] = {
            "dtype": getattr(torch, config.torch_dtype),
            "revision": config.base_revision,
            "output_loading_info": True,
        }
        if device_map:
            kwargs["device_map"] = device_map
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        base_cfg = AutoConfig.from_pretrained(config.base_model, revision=config.base_revision)
        if base_cfg.model_type in {"qwen3_5", "qwen3_5_text"}:
            # Qwen3.5 checkpoints are multimodal; AutoModel would hand back the wrapper with
            # a vision tower. Load the text tower through its causal-LM class, which maps the
            # checkpoint's weight names, and keep only the decoder (the output head is tied to
            # the input embeddings, which the KL reference reads instead).
            import transformers

            lm, loading_info = cast(
                tuple[transformers.Qwen3_5ForCausalLM, dict[str, Any]],
                transformers.Qwen3_5ForCausalLM.from_pretrained(
                    config.base_model, config=base_cfg.get_text_config(), **kwargs
                ),
            )
            torso = lm.model
            decoder_prefix = "model."
        elif base_cfg.model_type in GEMMA4_CLASSES:
            # Gemma 4 checkpoints are multimodal too, but the Qwen trick does not carry
            # over: Gemma4ForCausalLM does not map the checkpoint's `model.language_model.*`
            # names and leaves every text weight randomly initialised, with only a
            # missing-keys warning. Load the whole model, whose class maps them, keep the
            # text decoder, and let the vision and audio encoders (0.47B) go. The 12B is
            # `gemma4_unified`, a class of its own with the same layout; the 26B-A4B is
            # `gemma4` with a mixture-of-experts block in every layer.
            import transformers

            full, loading_info = getattr(
                transformers, GEMMA4_CLASSES[base_cfg.model_type]
            ).from_pretrained(config.base_model, **kwargs)
            torso = full.model.language_model
            decoder_prefix = "model.language_model."
            del full
        else:
            torso, loading_info = AutoModel.from_pretrained(config.base_model, **kwargs)
            decoder_prefix = ""
        # The discarded LM head and multimodal encoders are not part of the torso.
        missing = sorted(
            key for key in loading_info["missing_keys"] if key.startswith(decoder_prefix)
        )
        if missing:
            raise ValueError(
                f"{config.base_model}: missing decoder weights ({len(missing)}): "
                f"{', '.join(missing[:5])}; refusing to use an incompletely loaded torso"
            )
        if config.host_embeddings:
            table = getattr(torso, "embed_tokens_per_layer", None)
            if table is not None:
                torso.embed_tokens_per_layer = HostEmbedding(table)
        torso.config.use_cache = True
        return torso

    @staticmethod
    def is_hybrid(torso: nn.Module) -> bool:
        """True for torsos with recurrent (linear-attention) layers, e.g. Qwen3.5.

        Their per-layer state is not a key/value cache, so the shared-prefix cache in
        infer.py cannot broadcast it yet.
        """
        cfg = getattr(torso, "config", None)  # a PEFT wrapper forwards this to the base
        return "linear_attention" in (getattr(cfg, "layer_types", None) or [])

    def attach_lora(self) -> None:
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=self.config.lora_targets,
            bias="none",
            # No PEFT task head -- our pointer head is the task head and is saved separately.
            task_type="FEATURE_EXTRACTION",
        )
        self.torso = get_peft_model(self.torso, lora_cfg)
        if self.config.expert_lora:  # after PEFT, which freezes every non-LoRA parameter
            self.attach_expert_lora()

    def freeze_torso(self) -> None:
        for p in self.torso.parameters():
            p.requires_grad_(False)

    def trainable_parameters(self) -> tuple[int, int]:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | dict[str, torch.Tensor],
        past_key_values: Any = None,
    ) -> torch.Tensor:
        out = self.torso(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=past_key_values is not None,
            return_dict=True,
        )
        # A torso split across GPUs (`device_map`) ends on its last GPU, not the head's.
        return out.last_hidden_state.to(next(self.head.parameters()).device)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        n_slots: torch.Tensor,
        labels: torch.Tensor | None = None,
        label_dist: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        past_key_values: Any = None,
        temperature: Any | None = None,
        opt_idx: torch.Tensor | None = None,
        prefix_end: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        readout = self.config.head_type == "token_readout"
        if opt_idx is None and not readout:
            raise ValueError("pointer head needs opt_idx (option token positions)")
        mask: torch.Tensor | dict[str, torch.Tensor] = attention_mask
        if readout and self.config.attention_mode == "prefix_bidir":
            if prefix_end is None:
                raise ValueError("attention_mode prefix_bidir needs prefix_end")
            dtype = self.torso.get_input_embeddings().weight.dtype
            mask = prefix_bidir_masks(self.torso.config, attention_mask, prefix_end, dtype)
        if readout and self.config.attention_mode == "prefix_bidir" and self.config.attn_split:
            # Long batches: the same attention as the mask above, as two unmasked SDPA calls
            # per row, which runs on a faster kernel. The mask is still built and passed, and
            # it is what short batches use. Installed once and left in place: a gradient
            # checkpoint's recompute must take the same path as the forward it repeats.
            assert prefix_end is not None  # checked above
            prefix_split_attention.install(self.torso, self.config.attn_split)
            prefix_split_attention.set_rows(prefix_end, attention_mask)
        hidden = self.encode(input_ids, mask, past_key_values=past_key_values)
        pooled = pool_last_token(hidden, attention_mask).to(torch.float32)
        if opt_idx is None or readout:
            logits = self.head(pooled, int(n_slots.max()))
        else:
            # Indices are relative to what was actually forwarded, so with a shared
            # prefix cache the caller passes suffix-relative positions and this works
            # unchanged -- `hidden` is the suffix in that case.
            options = gather_options(hidden, opt_idx).to(torch.float32)
            logits = self.head(pooled, options)

        logits = apply_temperature(
            logits, self.config.temperature if temperature is None else temperature
        )

        log_probs = masked_log_softmax(logits, n_slots)
        out: dict[str, torch.Tensor] = {"logits": logits, "log_probs": log_probs}

        per_example: torch.Tensor | None = None
        if label_dist is not None:
            # Soft targets (ordinal smoothing for score questions). Masked entries are
            # -inf in log_probs but carry zero target mass, so zero them before the dot
            # product to avoid 0 * -inf = NaN.
            safe = torch.where(torch.isinf(log_probs), torch.zeros_like(log_probs), log_probs)
            per_example = -(label_dist * safe).sum(dim=-1)
        elif labels is not None:
            per_example = F.nll_loss(log_probs, labels, reduction="none")

        if per_example is not None:
            if weights is None:
                out["loss"] = per_example.mean()
            else:
                # Weighted mean, not weighted sum: keeps the loss scale (and so the
                # effective learning rate) independent of how the weights are set.
                w = weights.to(per_example.dtype)
                out["loss"] = (per_example * w).sum() / w.sum().clamp_min(1e-8)
        return out

    def save_pretrained(self, path: str) -> None:
        from safetensors.torch import save_file

        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, CONFIG_NAME), "w", encoding="utf-8") as fh:
            fh.write(self.config.to_json())
        state = {k: v.detach().cpu().contiguous() for k, v in self.head.state_dict().items()}
        save_file(state, os.path.join(path, "head.safetensors"), metadata={"format": "pt"})
        if self.config.use_lora:
            self.torso.save_pretrained(os.path.join(path, "lora"))
        if self.config.expert_lora:
            save_file(
                expert_lora.state_dict(self.torso),
                os.path.join(path, "lora", expert_lora.FILE),
                metadata={"format": "pt"},
            )
        self.tokenizer.save_pretrained(path)

    @classmethod
    def load(
        cls,
        path: str,
        *,
        device_map: str | None = None,
        attn_implementation: str | None = None,
        trainable: bool = False,
        host_embeddings: bool | None = None,
        quant_mode: str = "per-forward",
        bf16_readout: bool = False,
    ) -> StrandsDeciderModel:
        """Load checkpoint `path` (a local directory or a Hub id) to serve it, or with
        `trainable` to train it on: the adapter trains, and the attention is the one training
        uses. `host_embeddings`, when given, replaces the checkpoint's setting. A model
        checkpoint (training.export_v2, a released v2 model) loads as its merged weights and
        its readout, to evaluate. A model checkpoint with a `quant/` folder (training.quantize)
        then has its quantized decoder layers installed, decoded in each forward
        (`quant_mode` "per-forward") or once at load ("dequantized"). Quantized checkpoints
        use a bf16 readout. Set `bf16_readout=True` for a matching unquantized v2 control."""
        from .decision import is_model_checkpoint  # here: decision imports this module

        path = checkpoint_dir(path)
        if is_model_checkpoint(path):
            quantized = quant.is_quantized(path)
            decision = DecisionConfig.load(path)
            config = StrandsDeciderConfig(
                base_model=path,
                head_type="token_readout",
                attention_mode=decision.attention_mode,
                max_length=decision.max_length_validated,
                temperature=decision.temperature,
                use_lora=False,
                host_embeddings=bool(host_embeddings),
            )
            model = cls.from_pretrained_base(
                config,
                device_map=device_map,
                attn_implementation=attn_implementation,
                reads_quant=True,
            )
            model.set_readout(path)
            if bf16_readout or quantized:
                model.head.to(torch.bfloat16)
            if quantized:
                quant.apply(model.torso, path, mode=quant_mode)
            return model
        if bf16_readout:
            raise ValueError("bf16_readout requires an exported, merged v2 checkpoint")
        config = StrandsDeciderConfig.from_json(config_path(path))
        config.base_revision = base_revision(path, config)
        if host_embeddings is not None:
            config.host_embeddings = host_embeddings
        # Check the checkpoint's own files before the torso loads its 2B weights. Without
        # this check, a checkpoint without its adapter loads and gives other probabilities.
        lora_dir = os.path.join(path, "lora")
        if config.use_lora and not os.path.isdir(lora_dir):
            raise FileNotFoundError(
                f"{lora_dir}: missing, but {os.path.basename(config_path(path))} sets use_lora"
            )
        head_state = load_head_state(path)
        tok = AutoTokenizer.from_pretrained(path)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if config.force_bos:  # saved with the tokenizer; this only guards a lossy save
            ensure_bos(tok)

        if trainable:
            quant.refuse_unread(config.base_model, "training", config.base_revision)
        torso = cls._load_torso(config, device_map, attn_implementation)
        impl = serving_attn_override(config, torso.config, trainable, attn_implementation)
        if impl:
            torso.set_attn_implementation(impl)

        if config.use_lora:
            from peft import PeftModel

            # Read on the host, then copied into the LoRA layers wherever the torso is. By
            # default PEFT reads onto torch's reported accelerator, which safetensors may not
            # address ("neuron" when torch_neuronx is installed).
            torso = PeftModel.from_pretrained(
                torso, lora_dir, is_trainable=trainable, torch_device="cpu"
            )

        # __init__ would re-attach LoRA on top of the adapter we just loaded, so build
        # the module directly and restore the head weights in place.
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.config = config
        obj.torso = torso
        obj.tokenizer = tok
        obj.head = build_head(config, cls.hidden_size(torso))
        obj.head.load_state_dict(head_state)
        obj.head.to(torch.float32)
        if config.expert_lora:
            from safetensors.torch import load_file

            obj.attach_expert_lora()
            expert_lora.load_state(torso, load_file(os.path.join(lora_dir, expert_lora.FILE)))
            for m in expert_lora.modules(torso).values():
                for p in expert_lora.PARTS:
                    getattr(m, p).requires_grad_(trainable)
        return obj


CONFIG_NAME = "strands_decider_config.json"
# Checkpoints saved before the rename, including the published strands-decider-2B-hobson-v19.
LEGACY_CONFIG_NAME = "hobson_config.json"


def config_path(path: str) -> str:
    """The config file `load` reads in checkpoint directory `path`: CONFIG_NAME, or
    LEGACY_CONFIG_NAME when only that one exists. Writers that update a checkpoint's
    config (calibrate) write to this same file, so `load` sees the update."""
    new = os.path.join(path, CONFIG_NAME)
    if not os.path.exists(new):
        legacy = os.path.join(path, LEGACY_CONFIG_NAME)
        if os.path.exists(legacy):
            return legacy
    return new


def base_revision(path: str, config: StrandsDeciderConfig) -> str | None:
    """The base model revision for checkpoint `path`: the config's, else the one its
    provenance.json (written by every Hugging Face export) records for the same base."""
    prov = os.path.join(path, "provenance.json")
    if config.base_revision or not os.path.exists(prov):
        return config.base_revision
    with open(prov, encoding="utf-8") as fh:
        meta = json.load(fh)
    return meta.get("base_model_revision") if meta.get("base_model") == config.base_model else None


def checkpoint_dir(path: str, revision: str | None = None) -> str:
    """`path` if it is a local directory, else the Hub model repo `path` downloaded to the
    Hub cache (`strands-decider serve <hub-org>/strands-decider-2B-<release>`). If that download fails for any reason (no
    such repo, private or gated, offline, a proxy error, not a valid repo id), the error
    names the path and gives the reason."""
    if os.path.isdir(path):
        return path
    try:
        return str(snapshot_download(path, revision=revision))
    except Exception as e:
        raise FileNotFoundError(
            f"{path}: not a local directory, and could not be downloaded from the "
            f"Hugging Face Hub: {type(e).__name__}: {e}"
        ) from e


def load_head_state(path: str) -> dict[str, torch.Tensor]:
    """The head weights: `head.safetensors`, written by `save_pretrained` and by the
    Hugging Face export. For local checkpoints trained before the slot-head removal
    `slot_head.pt` is read as a fallback (pointer heads were pickled under that filename
    too). Raises FileNotFoundError if neither is present."""
    st = os.path.join(path, "head.safetensors")
    if os.path.exists(st):
        from safetensors.torch import load_file

        loaded: dict[str, torch.Tensor] = load_file(st)
        return loaded
    pt = os.path.join(path, "slot_head.pt")
    if os.path.exists(pt):
        import warnings

        warnings.warn(
            f"{pt}: loading from the pre-pointer pickle filename. Re-save with "
            "`model.save_pretrained(path)` to write head.safetensors.",
            UserWarning,
            stacklevel=2,
        )
        # weights_only=True refuses pickle code; it has been the torch default since 2.6.
        state: dict[str, torch.Tensor] = torch.load(pt, map_location="cpu", weights_only=True)
        return state
    raise FileNotFoundError(f"{path}: neither head.safetensors nor slot_head.pt is present")
