"""Per-request validation and prefix-cache keys for V2 decisions."""

from __future__ import annotations

import hashlib
from typing import NoReturn

import numpy as np
from vllm.exceptions import VLLMValidationError
from vllm.v1.engine import EngineCoreRequest

from strands_decider import core

from . import PLUGIN_ARCHITECTURES, PREFIX_END_KEY

_PLUGIN_ARCHITECTURE_SET = frozenset(PLUGIN_ARCHITECTURES.values())

_NEUTRAL = {
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.0,
    "repetition_penalty": 1.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
}
_KEYS = "_strands_decider_cache_keys"


def install() -> None:
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.engine.core import EngineCore

    preprocess = EngineCore.preprocess_add_request
    extra_keys = kv_cache_utils.generate_block_hash_extra_keys

    def preprocess_add_request(self, request):
        if _PLUGIN_ARCHITECTURE_SET.intersection(self.vllm_config.model_config.architectures):
            boundary = _check(request)
            setattr(request.sampling_params, _KEYS, _cache_keys(request, boundary))
            request.block_hashes = None
        return preprocess(self, request)

    def generate_block_hash_extra_keys(request, start_token_idx, end_token_idx, start_mm_idx):
        keys, next_mm_idx = extra_keys(request, start_token_idx, end_token_idx, start_mm_idx)
        decision = getattr(request.sampling_params, _KEYS, None)
        if decision is None:
            return keys, next_mm_idx
        boundary, state, question = decision
        added = (("decider_state", state),) if start_token_idx == 0 else ()
        if end_token_idx > boundary:
            added += (("decider_question", question),)
        return (tuple(keys or ()) + added if added else keys), next_mm_idx

    EngineCore.preprocess_add_request = preprocess_add_request
    kv_cache_utils.generate_block_hash_extra_keys = generate_block_hash_extra_keys


def _refuse(message: str, parameter: str) -> NoReturn:
    raise VLLMValidationError(f"strands-decider: {message}", parameter=parameter)


def _check(request: EngineCoreRequest) -> int:
    params = request.sampling_params
    length = len(request.prompt_token_ids)
    boundary = (params.extra_args or {}).get(PREFIX_END_KEY)
    if type(boundary) is not int or not 1 <= boundary < length:
        _refuse(
            f"vllm_xargs.{PREFIX_END_KEY} must be an integer S with 1 <= S < L = {length}; "
            f"got {boundary!r}",
            f"vllm_xargs.{PREFIX_END_KEY}",
        )
    if params.max_tokens != 1:
        _refuse(f"max_tokens must be 1, not {params.max_tokens}", "max_tokens")
    for name, neutral in _NEUTRAL.items():
        if getattr(params, name) != neutral:
            _refuse(f"{name} must be {neutral}, not {getattr(params, name)}", name)
    if 0 < params.top_k < core.MAX_CODES:
        _refuse(f"top_k {params.top_k} can drop answer codes; send -1 or 0", "top_k")
    for name in ("logit_bias", "bad_words", "structured_outputs"):
        if getattr(params, name):
            _refuse(f"{name} would change or drop answer codes", name)
    if (
        not params.allowed_token_ids
        and params.logprobs != -1
        and (params.logprobs or 0) < core.MAX_CODES
    ):
        _refuse(
            f"send allowed_token_ids or logprobs {core.MAX_CODES}",
            "allowed_token_ids",
        )
    return boundary


def _cache_keys(request: EngineCoreRequest, boundary: int) -> tuple[int, bytes, bytes]:
    prompt = request.prompt_token_ids
    state = hashlib.sha256(b"strands-decider/state\0")
    state.update(np.asarray(prompt[:boundary], dtype=np.uint64).tobytes())
    # Two different images share the same <|image|> placeholder token ids, so the token stream
    # alone can't distinguish them; mix each image's content hash into the state key.
    for feature in request.mm_features or ():
        if feature.mm_position.offset < boundary:
            state.update(b"\0mm\0" + feature.mm_hash.encode("ascii"))
    question = hashlib.sha256(b"strands-decider/question\0" + state.digest())
    question.update(np.asarray(prompt[boundary:], dtype=np.uint64).tobytes())
    return boundary, state.digest(), question.digest()
