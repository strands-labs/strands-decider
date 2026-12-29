"""Image placeholders are counted the way the vision tower produces them, for every image the core
resizes, so vLLM never gets more placeholders than embeddings."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from vllm.model_executor.models.gemma4_mm import Gemma4ProcessingInfo

from strands_decider import core
from strands_decider.vllm.model import resize_is_off, unresized_soft_tokens

UNIT, BUDGET = 48, 280
# Originals of every aspect ratio from 1:20 to 20:1, small and large.
SIZES = [
    (w, h)
    for w in (60, 224, 500, 1000, 1200, 2000, 3000, 4000)
    for h in (60, 224, 500, 1000, 1200, 2000, 3000, 4000)
    if max(w, h) / min(w, h) <= 20
]


def vllm_count(width, height):
    """vLLM 0.34's own count, which assumes the processor resizes the image."""
    vision = SimpleNamespace(patch_size=16, pooling_kernel_size=3, default_output_length=BUDGET)
    info = SimpleNamespace(get_hf_config=lambda: SimpleNamespace(vision_config=vision))
    return Gemma4ProcessingInfo._compute_num_soft_tokens(info, width, height)


@pytest.mark.parametrize(("width", "height"), SIZES)
def test_core_sized_image_gets_the_cores_count(width, height):
    # The count the prompt ids were rendered with, so vLLM's expansion gives them back.
    resized = core.resized_size(width, height)
    assert unresized_soft_tokens(*resized, UNIT, BUDGET) == core.soft_tokens(width, height)


def test_vllm_overcounts_a_wide_core_sized_image():
    # Why the processor is overridden: a 2000 x 1000 image is 1104 x 528 after the core's resize,
    # 253 embeddings, but vLLM 0.34 resizes it again in its count. vLLM 0.35 fixes this
    # (vllm-project/vllm#67168); when this fails, the override in model.py can go.
    assert core.resized_size(2000, 1000) == (1104, 528)
    assert unresized_soft_tokens(1104, 528, UNIT, BUDGET) == 253
    assert vllm_count(1104, 528) == 264


def test_shapes_the_count_is_not_exact_for_keep_vllms():
    assert unresized_soft_tokens(1100, 528, UNIT, BUDGET) is None  # not a multiple of 48
    assert unresized_soft_tokens(48 * 20, 48 * 15, UNIT, BUDGET) is None  # 300 > 280


@pytest.mark.parametrize(
    ("kwargs", "off"),
    [
        ({"do_resize": False}, True),
        ({"images_kwargs": {"do_resize": False}}, True),
        ({}, False),
        ({"do_resize": True}, False),
        ({"images_kwargs": {"do_resize": True}}, False),
        ({"images_kwargs": None}, False),
    ],
)
def test_resize_is_off_only_when_the_prompt_says_so(kwargs, off):
    assert resize_is_off(kwargs) is off
