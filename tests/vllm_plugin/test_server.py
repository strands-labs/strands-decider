"""Routes, refusals, error isolation, and question scheduling."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math

import pytest
from PIL import Image
from vllm.exceptions import VLLMValidationError

from strands_decider import core
from strands_decider.vllm.cli import parser
from strands_decider.vllm.decider import vllm_ids
from strands_decider.vllm.settings import settings

OPEN, SOFT, CLOSE = (core.CONTROL_TOKEN_IDS[t] for t in ("<|image>", "<|image|>", "<image|>"))

QUESTIONS = {
    "choice": {"type": "choice", "instructions": "Which?", "criteria": {"a": None, "b": None}},
    "yes": {"type": "noul", "instructions": "Is it?"},
    "score": {"type": "score", "instructions": "How much?", "criteria": ["low", "high"]},
}
TEXT = {"state": "A ticket.", "questions": QUESTIONS}


def _png(width: int = 96, height: int = 96, colour: tuple[int, int, int] = (12, 34, 56)) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def test_text_request_and_sagemaker_routes(server):
    service = server()
    with service.client as client:
        for path in ("/health", "/ping"):
            health = client.get(path)
            assert health.status_code == 200
            assert health.json()["inputs"] == ["text"]
        response = client.post("/v1/systemone", json=TEXT)
        assert client.post("/invocations", json=TEXT).status_code == 200
        service.engine.healthy = False
        assert client.get("/ping").status_code == 503
    assert service.engine.shut
    body = response.json()
    assert response.status_code == 200 and body["answers"]["choice"]["choice"] == "a"
    assert body["answers"]["yes"]["noul"] == pytest.approx(
        math.exp(-1) / (1 + math.exp(-1)), abs=1e-4
    )
    rendered = core.render(core.Request.model_validate(TEXT), service.settings.tokenizer)
    assert body["usage"] == {
        "input_tokens": rendered.input_tokens,
        "output_tokens": 3,
        "cached_tokens": 21,
    }
    for (prompt, params), question in zip(
        service.engine.calls[:3], rendered.questions.values(), strict=True
    ):
        assert prompt == {"prompt_token_ids": list(question.ids)}
        assert params.max_tokens == 1
        assert params.allowed_token_ids == list(question.code_token_ids)
        assert params.extra_args == {"prefix_end": question.state_len}


def test_image_request_passes_pixels_through(server, image_checkpoint):
    service = server(path=image_checkpoint)
    body = {"state": "Look.", "images": [_png()], "questions": QUESTIONS}
    with service.client as client:
        health = client.get("/health").json()
        assert health["inputs"] == ["text", "image"]
        response = client.post("/v1/systemone", json=body)
    assert response.status_code == 200
    assert len(service.engine.calls) == 3
    for prompt, _ in service.engine.calls:
        assert set(prompt) == {"prompt_token_ids", "multi_modal_data", "mm_processor_kwargs"}
        assert len(prompt["multi_modal_data"]["image"]) == 1
        pil = prompt["multi_modal_data"]["image"][0]
        assert isinstance(pil, Image.Image) and pil.mode == "RGB"
        assert prompt["mm_processor_kwargs"] == {"do_resize": False}


def test_each_image_reaches_vllm_as_one_placeholder(server, image_checkpoint, expand):
    # The core renders every placeholder of an image; vLLM's processor expects one per image and
    # writes the rest. Sending the core's span would leave the extra placeholders in the prompt.
    service = server(path=image_checkpoint)
    body = {
        "state": "One, then another.",
        "images": [_png(96, 96), _png(120, 80, colour=(200, 10, 10))],
        "questions": QUESTIONS,
    }
    rendered = core.render(core.Request.model_validate(body), service.settings.tokenizer)
    with service.client as client:
        response = client.post("/v1/systemone", json=body)
    assert response.status_code == 200
    for (prompt, params), question in zip(
        service.engine.calls, rendered.questions.values(), strict=True
    ):
        sent = prompt["prompt_token_ids"]
        assert sent.count(SOFT) == 2 and OPEN not in sent and CLOSE not in sent
        assert sent == vllm_ids(question.ids, rendered.images)
        # vLLM's expansion gives back the core's prompt, so S still marks the end of the state.
        assert expand(prompt) == list(question.ids)
        assert params.extra_args == {"prefix_end": question.state_len}


@pytest.mark.parametrize(("width", "height"), [(2000, 1000), (300, 900), (90, 1800)])
def test_wide_and_tall_images_are_answered(server, image_checkpoint, width, height):
    # Shapes whose core size vLLM 0.34 counted a block too many (2:1, 1:3, 1:20).
    service = server(path=image_checkpoint)
    body = {"state": "Look.", "images": [_png(width, height)], "questions": QUESTIONS}
    with service.client as client:
        response = client.post("/v1/systemone", json=body)
    assert response.status_code == 200
    prompt, _ = service.engine.calls[0]
    assert prompt["multi_modal_data"]["image"][0].size == core.resized_size(width, height)


def test_vllm_ids_keeps_the_text_around_each_image(image_checkpoint):
    tokenizer = settings(parser().parse_args(["serve", image_checkpoint])).tokenizer
    body = {
        "state": "Before. After.",
        "images": [_png(96, 96), _png(96, 96)],
        "questions": QUESTIONS,
    }
    rendered = core.render(core.Request.model_validate(body), tokenizer)
    ids = next(iter(rendered.questions.values())).ids
    first, second = rendered.images
    expected = [
        *ids[: first.start - 1],
        SOFT,
        *ids[first.end + 1 : second.start - 1],
        SOFT,
        *ids[second.end + 1 :],
    ]
    assert vllm_ids(ids, rendered.images) == expected
    assert vllm_ids(ids, ()) == list(ids)


def test_image_request_fails_when_vllm_changes_the_ids(server, image_checkpoint):
    # The prompt-id check stays on for images: a processor that expands an image to a different
    # span than the core's would shift S and the image tokens.
    service = server(path=image_checkpoint, expand=False)
    body = {"state": "Look.", "images": [_png()], "questions": QUESTIONS}
    with service.client as client:
        response = client.post("/v1/systemone", json=body)
    assert response.status_code == 500


def test_image_request_is_refused_on_text_only_checkpoint(server):
    service = server()
    body = {"state": "Look.", "images": [_png()], "questions": QUESTIONS}
    with service.client as client:
        response = client.post("/v1/systemone", json=body)
    assert response.status_code == 422
    assert service.engine.calls == []


def test_too_many_images_are_refused(server, image_checkpoint):
    service = server("--max-images", "1", path=image_checkpoint)
    body = {"state": "Look.", "images": [_png(), _png(colour=(90, 90, 90))], "questions": QUESTIONS}
    with service.client as client:
        response = client.post("/v1/systemone", json=body)
    assert response.status_code == 422
    assert service.engine.calls == []


def test_first_question_seeds_cache_and_failure_cancels_rest(server):
    service = server()
    order: list[str] = []
    completed: list[str] = []
    cancelled: list[str] = []
    generate = service.engine.generate

    async def ordered(prompt, params, request_id):
        order.append(request_id)
        if len(order) == 1:
            await asyncio.sleep(0.02)
            async for output in generate(prompt, params, request_id):
                yield output
            completed.append(request_id)
            return
        assert completed
        if len(order) == 2:
            raise RuntimeError("boom")
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.append(request_id)
            raise
        yield

    service.engine.generate = ordered
    with service.client as client:
        assert client.post("/v1/systemone", json=TEXT).status_code == 500
    assert cancelled == [order[2]]


@pytest.mark.parametrize(
    "body",
    [
        {"images": ["aW1hZ2U="], "questions": QUESTIONS},
        {"images": None, "questions": QUESTIONS},
        {"questions": QUESTIONS, "audio": []},
        {"questions": {}},
        {"state": "word " * 9000, "questions": QUESTIONS},
        "{",
        "[]",
    ],
)
def test_bad_request_is_422_and_server_recovers(server, body):
    service = server()
    content = body if isinstance(body, str) else json.dumps(body)
    with service.client as client:
        response = client.post(
            "/v1/systemone", content=content, headers={"content-type": "application/json"}
        )
        assert response.status_code == 422
        assert service.engine.calls == []
        assert client.post("/v1/systemone", json=TEXT).status_code == 200


def test_body_limit_is_enforced_before_rendering(server):
    service = server()
    with service.client as client:
        response = client.post("/v1/systemone", content=b"x" * (2**20 + 1))
    assert response.status_code == 413 and service.engine.calls == []


def test_body_limit_is_enforced_on_a_body_without_a_length(server):
    # A chunked body has no Content-Length, so the limit is checked as it streams in.
    service = server()
    chunks = (b"x" * 2**16 for _ in range(17))
    with service.client as client:
        response = client.post("/v1/systemone", content=chunks)
    assert response.status_code == 413 and service.engine.calls == []


@pytest.mark.parametrize(
    ("failure", "status"),
    [
        (VLLMValidationError("strands-decider: no", parameter="x"), 422),
        (RuntimeError("/srv/private/path: boom"), 500),
    ],
)
def test_engine_failure_is_isolated_and_server_recovers(server, failure, status):
    service = server(fail=failure)
    with service.client as client:
        response = client.post("/v1/systemone", json=TEXT)
        assert response.status_code == status and "private" not in response.text
        if status == 500:
            assert set(response.json()) == {"detail", "error_id"}
        service.engine.fail = None
        assert client.post("/v1/systemone", json=TEXT).status_code == 200


def test_the_body_limit_holds_the_largest_image_the_core_accepts():
    from strands_decider.core.images import MAX_IMAGE_BYTES
    from strands_decider.vllm import server as module

    assert module._PER_IMAGE_BODY >= math.ceil(MAX_IMAGE_BYTES / 3) * 4
