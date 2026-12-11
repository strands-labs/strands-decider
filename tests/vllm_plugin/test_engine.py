"""Request refusals and prefix-cache keys on vLLM's EngineCore."""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest
from vllm import SamplingParams
from vllm.exceptions import VLLMValidationError
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.sampling_params import StructuredOutputsParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.engine import EngineCoreRequest, PrefixHashConfig
from vllm.v1.engine.core import EngineCore

from strands_decider.vllm import PLUGIN_ARCHITECTURE, PLUGIN_ARCHITECTURE_UNIFIED, register

BLOCK = 16
PROMPT = list(range(100, 140))
_ids = itertools.count()


@pytest.fixture(scope="module")
def preprocess():
    register()
    kv_cache_utils.init_none_hash(sha256)
    hasher = kv_cache_utils.get_request_block_hasher(BLOCK, sha256)
    frontend = PrefixHashConfig("sha256", BLOCK, kv_cache_utils.NONE_HASH)

    def run(
        prompt=PROMPT,
        boundary=24,
        *,
        architecture=PLUGIN_ARCHITECTURE,
        image=False,
        image_offset=4,
        image_hash="image-a",
        cache_salt=None,
        block_hashes=None,
        **sampling,
    ):
        config = SimpleNamespace(
            model_config=SimpleNamespace(architectures=[architecture]),
            additional_config={},
            watermark_config=None,
            lora_config=None,
            aux_output_config=SimpleNamespace(object_key_prefix=None),
        )
        engine = SimpleNamespace(
            vllm_config=config,
            mm_receiver_cache=None,
            prefix_hash_config=frontend,
            request_block_hasher=hasher,
        )
        params = {"max_tokens": 1, "logprobs": 2, "allowed_token_ids": [7, 8], **sampling}
        features = None
        if image:
            features = [
                MultiModalFeatureSpec(
                    data=None,
                    modality="image",
                    identifier="image",
                    mm_position=PlaceholderRange(offset=image_offset, length=6),
                    mm_hash=image_hash,
                )
            ]
        request = EngineCoreRequest(
            request_id=f"r{next(_ids)}",
            prompt_token_ids=list(prompt),
            mm_features=features,
            sampling_params=SamplingParams(
                extra_args={"prefix_end": boundary} if boundary is not None else {}, **params
            ),
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=cache_salt,
            data_parallel_rank=None,
            block_hashes=block_hashes,
        )
        return EngineCore.preprocess_add_request(engine, request)[0].block_hashes

    return run


@pytest.mark.parametrize("boundary", [1, 24, 39])
@pytest.mark.parametrize("architecture", [PLUGIN_ARCHITECTURE, PLUGIN_ARCHITECTURE_UNIFIED])
def test_valid_decision_passes(preprocess, architecture, boundary):
    assert preprocess(boundary=boundary, architecture=architecture)


@pytest.mark.parametrize(
    ("boundary", "sampling", "parameter"),
    [
        *[(value, {}, "vllm_xargs.prefix_end") for value in (None, 0, 40, -1, "9", 9.0, True)],
        (24, {"max_tokens": 2}, "max_tokens"),
        (24, {"temperature": 0.7}, "temperature"),
        (24, {"top_p": 0.9}, "top_p"),
        (24, {"min_p": 0.1}, "min_p"),
        (24, {"repetition_penalty": 1.1}, "repetition_penalty"),
        (24, {"presence_penalty": 0.5}, "presence_penalty"),
        (24, {"frequency_penalty": -0.5}, "frequency_penalty"),
        (24, {"top_k": 64}, "top_k"),
        (24, {"logit_bias": {7: 5.0}}, "logit_bias"),
        (24, {"bad_words": ["A"]}, "bad_words"),
        (24, {"structured_outputs": StructuredOutputsParams(regex="A")}, "structured_outputs"),
        (24, {"allowed_token_ids": None, "logprobs": 2}, "allowed_token_ids"),
    ],
)
def test_invalid_decision_is_refused(preprocess, boundary, sampling, parameter):
    with pytest.raises(VLLMValidationError) as raised:
        preprocess(boundary=boundary, **sampling)
    assert raised.value.parameter == parameter


def test_images_pass_through(preprocess):
    assert preprocess(image=True)


def test_cache_key_distinguishes_images_in_the_state(preprocess):
    # Two different images at the same placeholder span share the same <|image|> token ids;
    # without salting the state key, the state block would false-hit between them.
    a = preprocess(image=True, image_hash="image-a")
    assert preprocess(image=True, image_hash="image-a") == a
    assert shared(a, preprocess(image=True, image_hash="image-b")) == 0


def shared(left, right):
    return next(
        (index for index, pair in enumerate(zip(left, right, strict=False)) if pair[0] != pair[1]),
        min(len(left), len(right)),
    )


def test_cache_reuses_only_full_state_blocks(preprocess):
    state = list(range(1000, 1040))
    qa, qb = list(range(2000, 2030)), list(range(3000, 3030))
    first = preprocess(state + qa, 40)
    assert preprocess(state + qa, 40) == first
    assert shared(first, preprocess(state + qb, 40)) == 2
    assert shared(first, preprocess([*state[:39], 7, *qa], 40)) == 0
    assert shared(first, preprocess(state + qa, 39)) == 0
    assert shared(first, preprocess(state + qa, 40, cache_salt="x")) == 0


def test_other_models_and_frontend_hashes(preprocess):
    plain = preprocess(architecture="Gemma4ForConditionalGeneration", max_tokens=2)
    assert plain[0] != preprocess()[0]
    frontend = [b"frontend"] * (len(PROMPT) // BLOCK)
    assert preprocess(block_hashes=frontend) == preprocess()
