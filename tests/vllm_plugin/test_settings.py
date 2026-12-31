"""Engine arguments, checkpoint refusals, and loopback defaults."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from strands_decider.vllm import PLUGIN_ARCHITECTURE, PLUGIN_ARCHITECTURE_UNIFIED, cli
from strands_decider.vllm.cli import parser
from strands_decider.vllm.settings import settings


@pytest.mark.parametrize(
    ("base_architecture", "plugin_architecture"),
    [
        ("Gemma4ForConditionalGeneration", PLUGIN_ARCHITECTURE),
        ("Gemma4UnifiedForConditionalGeneration", PLUGIN_ARCHITECTURE_UNIFIED),
    ],
)
def test_engine_arguments_are_minimal_and_text_only(
    checkpoint, base_architecture, plugin_architecture
):
    path = Path(checkpoint)
    content = json.loads((path / "config.json").read_text())
    (path / "config.json").write_text(json.dumps({**content, "architectures": [base_architecture]}))
    config = settings(parser().parse_args(["serve", checkpoint]))
    engine = config.engine_args
    assert engine.model == checkpoint
    assert engine.hf_overrides == {
        "architectures": [plugin_architecture],
        "text_config": {"use_bidirectional_attention": None},
    }
    assert engine.limit_mm_per_prompt == {"image": 0, "video": 0, "audio": 0}
    assert config.max_images == 0
    assert (engine.dtype, engine.enable_chunked_prefill, engine.enable_prefix_caching) == (
        "bfloat16",
        False,
        True,
    )
    assert (engine.logprobs_mode, engine.max_logprobs) == ("processed_logprobs", 255)
    assert engine.prefix_caching_hash_algo == "sha256"


def test_image_checkpoint_raises_the_mm_cap(image_checkpoint):
    config = settings(parser().parse_args(["serve", image_checkpoint]))
    assert config.engine_args.limit_mm_per_prompt == {"image": 4, "video": 0, "audio": 0}
    assert config.max_images == 4


def test_image_checkpoint_honours_max_images(image_checkpoint):
    config = settings(parser().parse_args(["serve", image_checkpoint, "--max-images", "1"]))
    assert config.engine_args.limit_mm_per_prompt["image"] == 1
    assert config.max_images == 1


def test_text_checkpoint_ignores_max_images(checkpoint):
    config = settings(parser().parse_args(["serve", checkpoint, "--max-images", "4"]))
    assert config.max_images == 0
    assert config.engine_args.limit_mm_per_prompt["image"] == 0


def test_bad_image_processor_stops_the_server(image_checkpoint):
    path = Path(image_checkpoint)
    (path / "processor_config.json").write_text(
        json.dumps(
            {
                "image_processor": {
                    "patch_size": 14,
                    "pooling_kernel_size": 3,
                    "max_soft_tokens": 280,
                }
            }
        )
    )
    with pytest.raises(SystemExit, match="can't take images here"):
        settings(parser().parse_args(["serve", image_checkpoint]))


@pytest.mark.parametrize(
    ("flags", "lengths"),
    [
        ([], (8192, 8193, 8193)),
        (["--max-length", "4096"], (4096, 4097, 4097)),
        (["--max-num-batched-tokens", "16384"], (8192, 8193, 16384)),
    ],
)
def test_context_reserves_the_answer_position(checkpoint, flags, lengths):
    config = settings(parser().parse_args(["serve", checkpoint, *flags]))
    engine = config.engine_args
    assert (config.max_length, engine.max_model_len, engine.max_num_batched_tokens) == lengths


def test_parallelism_flags_thread_into_engine_args(checkpoint):
    default = settings(parser().parse_args(["serve", checkpoint])).engine_args
    assert (default.tensor_parallel_size, default.data_parallel_size) == (1, 1)
    custom = settings(
        parser().parse_args(
            [
                "serve",
                checkpoint,
                "--tensor-parallel-size",
                "2",
                "--data-parallel-size",
                "4",
            ]
        )
    ).engine_args
    assert (custom.tensor_parallel_size, custom.data_parallel_size) == (2, 4)


def test_too_small_batch_budget_is_refused(checkpoint):
    args = parser().parse_args(
        ["serve", checkpoint, "--max-length", "4096", "--max-num-batched-tokens", "4096"]
    )
    with pytest.raises(SystemExit, match="at least --max-length"):
        settings(args)


@pytest.mark.parametrize(
    ("file", "change", "problem"),
    [
        ("decision_config.json", {"attention_mode": "causal"}, "attention_mode"),
        ("config.json", {"architectures": ["LlamaForCausalLM"]}, "this release serves"),
    ],
)
def test_bad_checkpoint_stops_before_engine_start(checkpoint, file, change, problem):
    path = Path(checkpoint)
    content = json.loads((path / file).read_text())
    (path / file).write_text(json.dumps({**content, **change}))
    with pytest.raises(SystemExit, match=problem):
        settings(parser().parse_args(["serve", checkpoint]))


def test_loopback_defaults(monkeypatch):
    assert parser().parse_args(["serve", "/checkpoint"]).host == "127.0.0.1"
    monkeypatch.setenv("VLLM_HOST_IP", "10.0.0.1")
    for key in ("GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("strands_decider.vllm.server.serve", lambda args: None)
    cli.main(["serve", "/checkpoint"])
    assert os.environ["VLLM_HOST_IP"] == "10.0.0.1"
    assert os.environ["GLOO_SOCKET_IFNAME"] == os.environ["NCCL_SOCKET_IFNAME"] == "lo"
