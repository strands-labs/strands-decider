"""Image placeholders are counted the way the vision tower produces them, for every image the core
resizes, so vLLM never gets more placeholders than embeddings."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PIL import Image
from vllm.model_executor.models.gemma4_mm import Gemma4MultiModalProcessor, Gemma4ProcessingInfo
from vllm.multimodal.parse import ImageProcessorItems, MultiModalDataItems
from vllm.multimodal.processing.processor import PromptReplacement

from strands_decider import core
from strands_decider.vllm.model import _Processor, resize_is_off, unresized_soft_tokens

OPEN, SOFT, CLOSE = (core.CONTROL_TOKEN_IDS[t] for t in ("<|image>", "<|image|>", "<image|>"))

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


def vllms_image_count(item_idx):
    return [OPEN, *[SOFT] * 999, CLOSE]  # stands in for vLLM 0.34's own replacement


@pytest.fixture
def prompt_updates(monkeypatch):
    """`_Processor._get_prompt_updates` over vLLM's updates for one image and one audio item, with
    the info vLLM would give it, so the test runs without a checkpoint."""
    image = PromptReplacement(modality="image", target=[SOFT], replacement=vllms_image_count)
    audio = PromptReplacement(modality="audio", target=[1], replacement=[2])
    monkeypatch.setattr(
        Gemma4MultiModalProcessor, "_get_prompt_updates", lambda self, *args: [image, audio]
    )
    processor = object.__new__(_Processor)
    vision = SimpleNamespace(patch_size=16, pooling_kernel_size=3, default_output_length=BUDGET)
    processor.info = SimpleNamespace(
        ctx=SimpleNamespace(get_merged_mm_kwargs=lambda kwargs: dict(kwargs)),
        get_hf_config=lambda: SimpleNamespace(
            vision_config=vision, boi_token_id=OPEN, eoi_token_id=CLOSE
        ),
        get_hf_processor=lambda **kwargs: SimpleNamespace(image_token_id=SOFT),
    )

    def run(sizes, kwargs):
        pixels = [Image.new("RGB", size) for size in sizes]
        items = MultiModalDataItems({"image": ImageProcessorItems(pixels)} if sizes else {})
        return processor._get_prompt_updates(items, kwargs, None), (image, audio)

    return run


def test_unresized_core_sized_images_get_the_encoders_count(prompt_updates):
    updates, (image, audio) = prompt_updates([(1104, 528), (768, 768)], {"do_resize": False})
    replaced, kept = updates
    assert kept is audio
    assert replaced.modality == "image" and replaced.target == image.target
    for item_idx, tokens in enumerate((253, 256)):
        details = replaced.replacement(item_idx)
        assert details.full == [OPEN, *[SOFT] * tokens, CLOSE]
        assert int(details.is_embed(details.full).sum()) == tokens


def test_an_image_the_count_is_not_exact_for_keeps_vllms(prompt_updates):
    updates, _ = prompt_updates([(1100, 528)], {"do_resize": False})
    assert updates[0].replacement(0) == vllms_image_count(0)


@pytest.mark.parametrize(
    ("sizes", "kwargs"),
    [([(1104, 528)], {}), ([(1104, 528)], {"do_resize": True}), ([], {"do_resize": False})],
)
def test_vllms_updates_are_kept_unless_an_image_is_sent_unresized(prompt_updates, sizes, kwargs):
    updates, vllms = prompt_updates(sizes, kwargs)
    assert list(updates) == list(vllms)
