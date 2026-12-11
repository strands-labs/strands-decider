"""Gemma 4 with the V2 readout and prefix-bidirectional attention.

Supports any strands-decider v2 checkpoint whose base is ``Gemma4ForConditionalGeneration``
(E2B, E4B, 26B-A4B, 31B) or ``Gemma4UnifiedForConditionalGeneration`` (12B).
``hidden_size``, ``vocab_size``, and layer count all come from the checkpoint's own
``hf_text_config`` rather than being hard-coded to E2B.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.config.model import PROCESSED_LOGPROBS_MODES
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.models.gemma4_mm import (
    Gemma4DummyInputsBuilder,
    Gemma4ForConditionalGeneration,
    Gemma4MultiModalProcessor,
    Gemma4ProcessingInfo,
)
from vllm.model_executor.models.gemma4_unified import (
    Gemma4UnifiedForConditionalGeneration,
    Gemma4UnifiedProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

from strands_decider import core

from . import logger
from .attention import PrefixBidirModelState

_READOUT_FILE = "readout.safetensors"
_READOUT_WEIGHT = "readout.weight"


def _check_config(config: VllmConfig) -> None:
    """Refuse vLLM settings that would change a decision or its attention mask."""
    model = config.model_config
    scheduler = config.scheduler_config
    cache = config.cache_config
    parallel = config.parallel_config
    checks = [
        (scheduler.enable_chunked_prefill, "chunked prefill is on"),
        (
            (scheduler.max_num_scheduled_tokens or model.max_model_len) < model.max_model_len,
            "--max-num-scheduled-tokens is below --max-model-len",
        ),
        (
            parallel.data_parallel_size > 1 and (parallel.enable_dbo or parallel.ubatch_size > 1),
            "micro-batching under data parallelism can split a prompt",
        ),
        (
            config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL,
            "cudagraph_mode FULL omits the prefix-bidirectional split",
        ),
        (
            model.logprobs_mode not in PROCESSED_LOGPROBS_MODES,
            "the codes require processed logprobs",
        ),
        (model.dtype != torch.bfloat16, "only bfloat16 is served"),
        (model.quantization is not None, "quantized weights are not served"),
        (cache.cache_dtype not in ("auto", "bfloat16"), "only a bf16 KV cache is served"),
        (model.enable_prompt_embeds, "prompt embeddings are not supported"),
        (
            cache.enable_prefix_caching
            and not str(cache.prefix_caching_hash_algo).startswith("sha256"),
            "prefix caching requires sha256 or sha256_cbor",
        ),
        (config.speculative_config is not None, "speculative decoding is not supported"),
        (config.kv_transfer_config is not None, "KV connectors are not supported"),
        (cache.kv_sharing_fast_prefill, "KV fast prefill is not supported"),
        (parallel.pipeline_parallel_size > 1, "pipeline parallelism is not supported"),
        (
            parallel.decode_context_parallel_size > 1 or parallel.prefill_context_parallel_size > 1,
            "context parallelism is not supported",
        ),
    ]
    problems = [message for wrong, message in checks if wrong]
    if problems:
        raise ValueError(
            "strands-decider cannot serve with this configuration:\n"
            + "\n".join(f"  - {problem}" for problem in problems)
        )


_SLIDING_WINDOW_MODULES = ("gemma4", "gemma4_unified")


@contextmanager
def _without_sliding_windows() -> Iterator[None]:
    import importlib

    patched: list[tuple[object, object]] = []
    for name in _SLIDING_WINDOW_MODULES:
        try:
            module = importlib.import_module(f"vllm.model_executor.models.{name}")
        except ImportError:
            continue
        attention = getattr(module, "Attention", None)
        if attention is None:
            continue

        def full_attention(*args, _attention=attention, **kwargs):
            return _attention(*args, **{**kwargs, "per_layer_sliding_window": None})

        module.Attention = full_attention
        patched.append((module, attention))
    try:
        yield
    finally:
        for module, attention in patched:
            module.Attention = attention


class _Decider:
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        _check_config(vllm_config)
        with _without_sliding_windows():
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        model = vllm_config.model_config
        raw = get_hf_file_to_dict("decision_config.json", model.model, model.revision)
        if raw is None:
            raise ValueError(f"strands-decider: {model.model!r} has no decision_config.json")
        decision = core.DecisionConfig.model_validate(raw)
        text = model.hf_text_config
        self.softcap = decision.final_logit_softcapping
        self.temperature = decision.temperature
        self.vocab_size = text.vocab_size
        self.register_buffer("code_ids", torch.tensor(decision.token_ids), persistent=False)
        self.readout = nn.Linear(
            text.hidden_size,
            len(decision.token_ids),
            bias=False,
            dtype=torch.bfloat16,
        )
        self.secondary_weights = [
            DefaultModelLoader.Source(
                model_or_path=model.model,
                revision=model.revision,
                prefix="readout.",
                fall_back_to_pt=False,
                allow_patterns_overrides=[_READOUT_FILE],
            )
        ]
        logger.info("strands-decider: readout over %d codes", len(decision.token_ids))

    @classmethod
    def get_model_state_cls(cls) -> type[PrefixBidirModelState]:
        return PrefixBidirModelState

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        values = self.readout(hidden_states).float()
        values = torch.tanh(values / self.softcap) * self.softcap / self.temperature
        logits = torch.full(
            (hidden_states.shape[0], self.vocab_size),
            float("-inf"),
            dtype=torch.float32,
            device=hidden_states.device,
        )
        logits[:, self.code_ids] = values
        return logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        readout: list[torch.Tensor] = []

        def model_weights():
            for name, weight in weights:
                if name == _READOUT_WEIGHT:
                    readout.append(weight)
                elif name != "weight":
                    yield name, weight

        loaded = super().load_weights(model_weights())
        if len(readout) != 1:
            raise ValueError(
                f"strands-decider: {_READOUT_FILE} was not loaded; use vLLM's default loader"
            )
        with torch.no_grad():
            self.readout.weight.copy_(readout[0])
        return loaded | {_READOUT_WEIGHT}


_register = MULTIMODAL_REGISTRY.register_processor(
    Gemma4MultiModalProcessor,
    info=Gemma4ProcessingInfo,
    dummy_inputs=Gemma4DummyInputsBuilder,
)

# The 12B's unified layout has its own ProcessingInfo in vLLM 0.34; reusing Gemma4ProcessingInfo
# wires the wrong `hf_text_config` into the multimodal preprocessor and keeps the model from
# serving.
_register_unified = MULTIMODAL_REGISTRY.register_processor(
    Gemma4MultiModalProcessor,
    info=Gemma4UnifiedProcessingInfo,
    dummy_inputs=Gemma4DummyInputsBuilder,
)


@_register
class StrandsDeciderForConditionalGeneration(_Decider, Gemma4ForConditionalGeneration):
    """Any Gemma4ForConditionalGeneration layout (E2B / E4B / 26B-A4B / 31B).

    Images are accepted when the checkpoint's decision_config lists them as an input and
    ``--max-images`` is positive.
    """


@_register_unified
class StrandsDeciderForUnifiedConditionalGeneration(
    _Decider, Gemma4UnifiedForConditionalGeneration
):
    """The unified Gemma 4 layout used by the 12B checkpoint.

    Images are accepted when the checkpoint's decision_config lists them as an input and
    ``--max-images`` is positive.
    """
