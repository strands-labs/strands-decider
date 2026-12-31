"""Render a System One request (text, and images when the checkpoint takes them) and answer it
through vLLM."""

from __future__ import annotations

import asyncio
import math
import uuid
from typing import Any

from PIL.Image import Image
from pydantic import ValidationError
from vllm import SamplingParams
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM

from strands_decider import core
from strands_decider.backends.images import image_pixels
from strands_decider.core.images import IMAGE_SOFT
from strands_decider.refusals import RequestRefused

from . import PREFIX_END_KEY
from .settings import Settings

_IMAGE_SOFT_ID = core.CONTROL_TOKEN_IDS[IMAGE_SOFT]


class Decider:
    def __init__(self, engine: AsyncLLM, settings: Settings) -> None:
        self.engine = engine
        self.settings = settings

    async def prepare(self, body: bytes | bytearray) -> core.RenderedRequest:
        return await asyncio.to_thread(self._render, body)

    async def answer(self, rendered: core.RenderedRequest) -> dict[str, Any]:
        questions = list(rendered.questions.values())
        pixels = await asyncio.to_thread(_pixels, rendered.images) if rendered.images else None
        images = rendered.images
        first = await self._ask(questions[0], images, pixels)
        try:
            async with asyncio.TaskGroup() as group:
                rest = [
                    group.create_task(self._ask(question, images, pixels))
                    for question in questions[1:]
                ]
        except ExceptionGroup as failed:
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
        if request.images and self.settings.max_images == 0:
            raise RequestRefused(core.NO_VISION)
        if len(request.images) > self.settings.max_images:
            raise RequestRefused(
                f"{len(request.images)} images; this server takes at most "
                f"{self.settings.max_images}"
            )
        try:
            return core.render(
                request, self.settings.tokenizer, max_length=self.settings.max_length
            )
        except ValueError as error:
            raise RequestRefused(str(error)) from error

    async def _ask(
        self,
        question: core.RenderedQuestion,
        images: tuple[core.RenderedImage, ...],
        pixels: list[Image] | None,
    ) -> tuple[list[float], int]:
        params = SamplingParams(
            max_tokens=1,
            logprobs=len(question.code_token_ids),
            allowed_token_ids=list(question.code_token_ids),
            extra_args={PREFIX_END_KEY: question.state_len},
            detokenize=False,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        prompt: dict[str, Any] = {"prompt_token_ids": vllm_ids(question.ids, images)}
        if pixels is not None:
            # Images are already resized by core; tell the processor not to resize again, so its
            # pixels match the transformers backend's.
            prompt["multi_modal_data"] = {"image": list(pixels)}
            prompt["mm_processor_kwargs"] = {"do_resize": False}
        outputs = [
            output
            async for output in self.engine.generate(
                prompt,
                params,
                f"sd-{uuid.uuid4().hex}",
            )
        ]
        output = outputs[-1]
        # vLLM expands each image back to its full span, so it must give back the rendered ids:
        # otherwise the image tokens or the state boundary S no longer line up with the core's.
        if list(output.prompt_token_ids) != list(question.ids):
            raise RuntimeError("vLLM changed the rendered prompt token ids")
        logprobs = output.outputs[0].logprobs[0]
        probabilities = [math.exp(logprobs[token].logprob) for token in question.code_token_ids]
        return probabilities, output.num_cached_tokens or 0


def vllm_ids(ids: tuple[int, ...], images: tuple[core.RenderedImage, ...]) -> list[int]:
    """The prompt as vLLM takes it. The core renders each image as its open token, one
    placeholder per soft token, and its close token; vLLM's Gemma 4 processor wants a single
    placeholder per image and writes the rest itself. So each image's span collapses to one
    `<|image|>`, last image first so the earlier offsets still hold."""
    out = list(ids)
    for image in reversed(images):
        out[image.start - 1 : image.end + 1] = [_IMAGE_SOFT_ID]
    return out


def _pixels(images: tuple[core.RenderedImage, ...]) -> list[Image]:
    """Each image's pixels as a resized PIL Image, so the vLLM processor builds the same encoder
    input as the transformers backend."""
    return [image_pixels(im) for im in images]


def _describe(error: ValidationError) -> str:
    parts = []
    for item in error.errors(include_url=False, include_input=False):
        where = ".".join(map(str, item["loc"]))
        message = item["msg"].removeprefix("Value error, ")
        parts.append(f"{where}: {message}" if where else message)
    return "; ".join(parts)
