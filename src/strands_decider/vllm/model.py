"""Gemma 4 with the V2 readout and prefix-bidirectional attention."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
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
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalKwargsItems
from vllm.multimodal.parse import ImageProcessorItems, MultiModalDataItems
from vllm.multimodal.processing.processor import (
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
    PromptUpdateInfo,
)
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


@contextmanager
def _without_sliding_windows() -> Iterator[None]:
    import vllm.model_executor.models.gemma4 as gemma4

    attention = gemma4.Attention

    def full_attention(*args, **kwargs):
        return attention(*args, **{**kwargs, "per_layer_sliding_window": None})

    gemma4.Attention = full_attention
    try:
        yield
    finally:
        gemma4.Attention = attention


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


def resize_is_off(kwargs: Mapping[str, object]) -> bool:
    """Whether a prompt's processor kwargs turn the image processor's resize off, at the top level
    or under `images_kwargs`, where the processor reads it from either."""
    nested = kwargs.get("images_kwargs")
    images = nested if isinstance(nested, Mapping) else {}
    return kwargs.get("do_resize", images.get("do_resize")) is False


def unresized_soft_tokens(width: int, height: int, unit: int, max_soft_tokens: int) -> int | None:
    """The vision tower's output for an image it gets at its own size: one embedding per
    `unit` x `unit` block. None when the sides aren't multiples of `unit` or the image is over the
    budget, the shapes this count isn't exact for."""
    if width % unit or height % unit:
        return None
    tokens = (width // unit) * (height // unit)
    return tokens if tokens <= max_soft_tokens else None


class _Processor(Gemma4MultiModalProcessor):
    """Gemma 4's processor, counting an image's placeholders from its own size when the prompt
    turns resize off.

    vLLM 0.34 counts every image as if the processor will resize it to the token budget, even when
    `do_resize` is False. The Decider sends images the core has already resized, and resizing one
    of those again can come out a block larger: a 1104 x 528 image is counted as 1152 x 528, 264
    placeholders for the encoder's 253 embeddings, and vLLM stops its engine. Here an image the
    core sized (both sides multiples of 48, within the budget) gets exactly the encoder's count;
    any other prompt keeps vLLM's. Fixed upstream in vLLM 0.35 (vllm-project/vllm#67168); drop
    this class when the plugin moves past 0.34."""

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        updates = super()._get_prompt_updates(mm_items, hf_processor_mm_kwargs, out_mm_kwargs)
        kwargs = self.info.ctx.get_merged_mm_kwargs(hf_processor_mm_kwargs)
        if "image" not in mm_items or not resize_is_off(kwargs):
            return updates
        images = mm_items.get_items("image", ImageProcessorItems)
        config = self.info.get_hf_config()
        vision = config.vision_config
        unit = vision.patch_size * vision.pooling_kernel_size
        token = self.info.get_hf_processor(**hf_processor_mm_kwargs).image_token_id

        def replace(original: PromptReplacement) -> PromptReplacement:
            fallback = original.replacement

            def placeholders(item_idx: int) -> PromptUpdateInfo:
                size = images.get_image_size(item_idx)
                tokens = unresized_soft_tokens(
                    size.width, size.height, unit, vision.default_output_length
                )
                if tokens is None:
                    return fallback(item_idx) if callable(fallback) else fallback
                ids = [config.boi_token_id, *[token] * tokens, config.eoi_token_id]
                return PromptUpdateDetails.select_token_id(ids, token)

            return PromptReplacement(
                modality="image", target=original.target, replacement=placeholders
            )

        return [
            replace(update)
            if isinstance(update, PromptReplacement) and update.modality == "image"
            else update
            for update in updates
        ]


_register = MULTIMODAL_REGISTRY.register_processor(
    _Processor,
    info=Gemma4ProcessingInfo,
    dummy_inputs=Gemma4DummyInputsBuilder,
)


@_register
class StrandsDeciderForConditionalGeneration(_Decider, Gemma4ForConditionalGeneration):
    """The E2B layout with the V2 readout and prefix-bidirectional attention. Images are accepted
    when the checkpoint's decision_config lists them as an input and `--max-images` is positive."""
