"""Render a text System One request and answer it through vLLM."""

from __future__ import annotations

import asyncio
import math
import uuid
from typing import Any

from pydantic import ValidationError
from vllm import SamplingParams
from vllm.sampling_params import RequestOutputKind

from strands_decider import core
from strands_decider.refusals import RequestRefused

from . import PREFIX_END_KEY
from .settings import Settings


class Decider:
    def __init__(self, engine: Any, settings: Settings) -> None:
        self.engine = engine
        self.settings = settings

    async def prepare(self, body: bytes | bytearray) -> core.RenderedRequest:
        return await asyncio.to_thread(self._render, body)

    async def answer(self, rendered: core.RenderedRequest) -> dict[str, Any]:
        questions = list(rendered.questions.values())
        first = await self._ask(questions[0])
        try:
            async with asyncio.TaskGroup() as group:
                rest = [group.create_task(self._ask(question)) for question in questions[1:]]
        except ExceptionGroup as failed:  # noqa: F821 -- 3.11+ builtin; ruff target is py310
            raise failed.exceptions[0] from None
        results = [first, *(task.result() for task in rest)]
        answers = core.read([row for row, _ in results], self.settings.config, rendered)
        return {
            "model": self.settings.served_name,
            "answers": answers,
            "usage": {
                "input_tokens": rendered.input_tokens,
                "output_tokens": len(answers),
                "cached_tokens": sum(cached for _, cached in results),
            },
        }

    def _render(self, body: bytes | bytearray) -> core.RenderedRequest:
        try:
            request = core.Request.model_validate_json(body)
        except ValidationError as error:
            raise RequestRefused(_describe(error)) from None
        if request.images:
            raise RequestRefused(core.NO_VISION)
        try:
            return core.render(
                request, self.settings.tokenizer, max_length=self.settings.max_length
            )
        except ValueError as error:
            raise RequestRefused(str(error)) from error

    async def _ask(self, question: core.RenderedQuestion) -> tuple[list[float], int]:
        params = SamplingParams(
            max_tokens=1,
            logprobs=len(question.code_token_ids),
            allowed_token_ids=list(question.code_token_ids),
            extra_args={PREFIX_END_KEY: question.state_len},
            detokenize=False,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        outputs = [
            output
            async for output in self.engine.generate(
                {"prompt_token_ids": list(question.ids)},
                params,
                f"sd-{uuid.uuid4().hex}",
            )
        ]
        output = outputs[-1]
        if list(output.prompt_token_ids) != list(question.ids):
            raise RuntimeError("vLLM changed the rendered prompt token ids")
        logprobs = output.outputs[0].logprobs[0]
        probabilities = [math.exp(logprobs[token].logprob) for token in question.code_token_ids]
        return probabilities, output.num_cached_tokens or 0


def _describe(error: ValidationError) -> str:
    parts = []
    for item in error.errors(include_url=False, include_input=False):
        where = ".".join(map(str, item["loc"]))
        message = item["msg"].removeprefix("Value error, ")
        parts.append(f"{where}: {message}" if where else message)
    return "; ".join(parts)
