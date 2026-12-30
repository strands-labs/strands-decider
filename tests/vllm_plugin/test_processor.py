"""vLLM counts each image's placeholders the way the core rendered them, for every image the core
resizes. The Decider sends core-resized pixels with `do_resize=False`, and expects vLLM to expand
each `<|image|>` back to the core's span: if the counts differed, the prompt-id check would fail
the request, and more placeholders than embeddings would stop vLLM's engine."""

from __future__ import annotations

import base64
import io

import pytest
from PIL import Image

from strands_decider import core
from strands_decider.backends.images import image_pixels
from strands_decider.vllm.decider import vllm_ids

# Originals of every aspect ratio from 1:20 to 20:1, small and large.
SIZES = [
    (w, h)
    for w in (60, 224, 500, 1000, 1104, 1200, 2000, 3000, 4000)
    for h in (60, 224, 500, 528, 1000, 1200, 2000, 3000, 4000)
    if max(w, h) / min(w, h) <= 20
]


@pytest.mark.parametrize(("width", "height"), SIZES)
def test_vllm_counts_a_core_resized_image_as_the_core_does(soft_tokens, width, height):
    resized = core.resized_size(width, height)
    assert soft_tokens(*resized, do_resize=False) == core.soft_tokens(width, height)


def test_a_wide_image_is_not_resized_twice(soft_tokens):
    # vLLM 0.34 resized an unresized image again in its count: 1104 x 528 became 1152 x 528, 264
    # placeholders for the encoder's 253 embeddings (vllm-project/vllm#67162, fixed in 0.35).
    assert core.resized_size(2000, 1000) == (1104, 528)
    assert soft_tokens(1104, 528, do_resize=False) == 253
    assert soft_tokens(1104, 528, do_resize=True) == 264


def _png(width: int, height: int) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 30, 30)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _render(tokenizer, sizes):
    request = core.Request.model_validate(
        {
            "state": "Look.",
            "images": [_png(w, h) for w, h in sizes],
            "questions": {"q": {"type": "noul", "instructions": "Is it red?"}},
        }
    )
    rendered = core.render(request, tokenizer)
    return rendered, rendered.questions["q"]


# One to three images a request; 0.34 miscounted every shape here but 224 x 224 and 640 x 480.
REQUESTS = [
    [(2000, 1000)],
    [(17, 3050)],
    [(224, 224), (3864, 17)],
    [(333, 3383), (640, 480)],
    [(48, 1829), (2000, 1000), (224, 224)],
]


@pytest.mark.parametrize("sizes", REQUESTS)
def test_vllm_builds_the_rendered_prompt_from_one_placeholder_per_image(processor, sizes):
    tokenizer, apply = processor
    rendered, question = _render(tokenizer, sizes)
    pixels = [image_pixels(image) for image in rendered.images]
    ids, counts = apply(vllm_ids(question.ids, rendered.images), pixels, {"do_resize": False})
    assert counts == [core.soft_tokens(w, h) for w, h in sizes]
    assert ids == list(question.ids)


def test_the_rendered_span_sent_as_is_gets_extra_placeholders(processor):
    tokenizer, apply = processor
    rendered, question = _render(tokenizer, [(224, 224)])
    pixels = [image_pixels(image) for image in rendered.images]
    ids, _ = apply(question.ids, pixels, {"do_resize": False})
    extra = ids.count(core.CONTROL_TOKEN_IDS["<|image|>"]) - question.ids.count(
        core.CONTROL_TOKEN_IDS["<|image|>"]
    )
    assert extra == rendered.images[0].tokens - 1


def test_resizing_a_core_resized_image_again_changes_its_count(processor):
    tokenizer, apply = processor
    rendered, question = _render(tokenizer, [(2000, 1000)])
    pixels = [image_pixels(image) for image in rendered.images]
    ids, counts = apply(vllm_ids(question.ids, rendered.images), pixels, {"do_resize": True})
    assert counts == [264]
    assert ids != list(question.ids)
