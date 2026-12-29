"""vLLM counts each image's placeholders the way the core rendered them, for every image the core
resizes. The Decider sends core-resized pixels with `do_resize=False`, and expects vLLM to expand
each `<|image|>` back to the core's span: if the counts differed, the prompt-id check would fail
the request, and more placeholders than embeddings would stop vLLM's engine."""

from __future__ import annotations

import pytest

from strands_decider import core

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
