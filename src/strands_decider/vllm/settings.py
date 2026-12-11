"""Validated text-only server settings and vLLM engine arguments."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vllm.engine.arg_utils import AsyncEngineArgs

from strands_decider import core
from strands_decider.modeling import checkpoint_dir

from . import PLUGIN_ARCHITECTURES


@dataclass(frozen=True)
class Settings:
    config: core.DecisionConfig
    tokenizer: Any
    engine_args: AsyncEngineArgs
    served_name: str
    max_length: int


def settings(args: argparse.Namespace) -> Settings:
    try:
        path = Path(checkpoint_dir(args.model, args.revision))
        config = core.DecisionConfig.load(path)
        tokenizer = core.load_tokenizer(path)
        architecture = json.loads((path / "config.json").read_text("utf-8"))["architectures"][0]
        plugin_architecture = PLUGIN_ARCHITECTURES.get(architecture)
        if plugin_architecture is None:
            supported = ", ".join(PLUGIN_ARCHITECTURES)
            raise ValueError(f"config.json names {architecture}; this release serves {supported}")
        max_length = args.max_length or config.max_length_validated
        engine_args = _engine_args(args, path, max_length, plugin_architecture)
    except (OSError, ValueError) as error:
        raise SystemExit(f"strands-decider-vllm serve: {args.model}: {error}") from None
    return Settings(config, tokenizer, engine_args, args.served_model_name, max_length)


def _engine_args(
    args: argparse.Namespace, path: Path, max_length: int, plugin_architecture: str
) -> AsyncEngineArgs:
    max_model_len = max_length + 1
    budget = args.max_num_batched_tokens or max_model_len
    if budget < max_model_len:
        raise ValueError("--max-num-batched-tokens must be at least --max-length + 1")
    return AsyncEngineArgs(
        model=str(path),
        served_model_name=[args.served_model_name],
        dtype="bfloat16",
        seed=0,
        hf_overrides={
            "architectures": [plugin_architecture],
            "text_config": {"use_bidirectional_attention": None},
        },
        max_model_len=max_model_len,
        max_num_batched_tokens=budget,
        max_num_seqs=args.max_num_seqs,
        enable_chunked_prefill=False,
        enable_prefix_caching=True,
        prefix_caching_hash_algo="sha256",
        generation_config="vllm",
        logprobs_mode="processed_logprobs",
        max_logprobs=core.MAX_CODES,
        gpu_memory_utilization=args.gpu_memory_utilization,
        limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0},
    )
