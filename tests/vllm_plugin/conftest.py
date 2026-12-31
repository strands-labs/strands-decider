"""A tiny text checkpoint and an async-engine stand-in for unit tests.

Every test module here imports `strands_decider.vllm.*`, which pulls in vLLM. The whole subtree
is skipped at collection time when vLLM is not installed — the base `pip install strands-decider`
path must not require the extra.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

# Skip the subtree when the real vllm is not installed. Require vllm.exceptions in particular,
# because `tests/` is on pytest's pythonpath (see [tool.pytest.ini_options] in pyproject.toml),
# so bare `import vllm` resolves to this `tests/vllm_plugin/` package's sibling if one exists and
# importorskip would not skip. The `vllm_plugin` rename keeps this directory from shadowing the
# real `vllm` package itself; requiring `vllm.exceptions` is defense in depth.
pytest.importorskip("vllm.exceptions")

# Set the plugin opt-in before any vllm-adjacent module import below triggers register(), and
# before pytest first invokes the module-scoped `preprocess` fixture in test_engine.py. A
# function-scoped autouse fixture would fire too late for that.
os.environ["STRANDS_DECIDER_VLLM_PLUGIN"] = "1"

from fastapi.testclient import TestClient
from tokenizers import AddedToken, Regex, Tokenizer, models, pre_tokenizers
from vllm.config import ModelConfig
from vllm.model_executor.models.gemma4_mm import Gemma4ProcessingInfo
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.processing.context import TimingContext
from vllm.multimodal.processing.inputs import ProcessorInputs

from strands_decider import core
from strands_decider.vllm.cli import parser
from strands_decider.vllm.server import build_app
from strands_decider.vllm.settings import settings


def toy_tokenizer() -> Tokenizer:
    specials = {"<pad>": 0, "<eos>": 1, "<unk>": 3, **core.CONTROL_TOKEN_IDS}
    vocab = {**specials, **dict(zip(core.CODES, core.CODE_TOKEN_IDS, strict=True))}
    free = (value for value in range(10, 1000) if value not in vocab.values())
    for word in ["\n", " ", ".", "<", ">", "/", '"', "=", "—", "answer", "model", "user"]:
        vocab[word] = next(free)
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex(r"\w+|\s|[^\w\s]"), behavior="isolated")
    tokenizer.add_special_tokens([AddedToken(token, special=True) for token in specials])
    return tokenizer


def _write_checkpoint(path, inputs):
    toy_tokenizer().save(str(path / "tokenizer.json"))
    decision = {
        "interface": "strands-decider",
        "format_version": 1,
        "prompt": "strands-chat",
        "inputs": list(inputs),
        "codes": list(core.CODES),
        "token_ids": list(core.CODE_TOKEN_IDS),
        "temperature": 1.0,
        "final_logit_softcapping": 30.0,
        "attention_mode": "prefix_bidir",
        "pooling": "last",
        "max_length_validated": 8192,
        "provenance": {
            "base_model": "google/gemma-4-E2B-it",
            "base_revision": "3e22461f65e89153144f8adb70e3b8c2cc9845a7",
        },
    }
    (path / "decision_config.json").write_text(json.dumps(decision))
    (path / "config.json").write_text(
        json.dumps({"architectures": ["Gemma4ForConditionalGeneration"], "text_config": {}})
    )
    if "image" in inputs:
        (path / "processor_config.json").write_text(
            json.dumps(
                {
                    "image_processor": {
                        "patch_size": 16,
                        "pooling_kernel_size": 3,
                        "max_soft_tokens": 280,
                    }
                }
            )
        )


@pytest.fixture
def checkpoint(tmp_path):
    _write_checkpoint(tmp_path, ["text"])
    return str(tmp_path)


@pytest.fixture
def image_checkpoint(tmp_path):
    _write_checkpoint(tmp_path, ["text", "image"])
    return str(tmp_path)


_GEMMA4_E2B = Path(__file__).parent.parent / "fixtures" / "gemma4_e2b"


@pytest.fixture(scope="session")
def processor(tmp_path_factory):
    """vLLM's real Gemma 4 multimodal processor, built on CPU without the model's weights. The
    configs in tests/fixtures/gemma4_e2b are StrandsAgents/strands-decider-E2B-gemma4-v2-2611's;
    the toy tokenizer stands in for its 32 MB one, with the image tokens at the same ids. Returns
    the core's tokenizer and a function from (prompt ids, images, mm_processor_kwargs) to the ids
    vLLM builds and each image's placeholder count."""
    path = tmp_path_factory.mktemp("gemma4_e2b")
    for name in ("config.json", "processor_config.json", "tokenizer_config.json"):
        shutil.copy(_GEMMA4_E2B / name, path / name)
    toy_tokenizer().save(str(path / "tokenizer.json"))
    model = ModelConfig(model=str(path), max_model_len=8192, limit_mm_per_prompt={"image": 4})
    built = MULTIMODAL_REGISTRY.create_processor(model)

    def apply(ids, images, kwargs):
        inputs = ProcessorInputs(
            prompt=list(ids),
            mm_data_items=built.info.parse_mm_data({"image": list(images)}),
            hf_processor_mm_kwargs=kwargs,
        )
        out = built.apply(inputs, TimingContext())
        placeholders = out["mm_placeholders"]["image"]
        return list(out["prompt_token_ids"]), [p.length - 2 for p in placeholders]

    return core.load_tokenizer(path), apply


_OPEN, _SOFT, _CLOSE = (
    core.CONTROL_TOKEN_IDS[token] for token in ("<|image>", "<|image|>", "<image|>")
)


_VISION = SimpleNamespace(patch_size=16, pooling_kernel_size=3, default_output_length=280)
_GEMMA4 = SimpleNamespace(get_hf_config=lambda: SimpleNamespace(vision_config=_VISION))


def vllm_soft_tokens(width, height, *, do_resize):
    """vLLM's own count of an image's placeholders, with E2B's vision config."""
    return Gemma4ProcessingInfo._compute_num_soft_tokens(
        _GEMMA4, width, height, do_resize=do_resize
    )


def expand_images(prompt):
    """What vLLM's Gemma 4 processor does to the ids: each `<|image|>` becomes its image's open
    token, one placeholder per soft token by vLLM's own count, and close token."""
    images = iter(prompt.get("multi_modal_data", {}).get("image", ()))
    kwargs = prompt.get("mm_processor_kwargs", {})
    out = []
    for token in prompt["prompt_token_ids"]:
        if token == _SOFT and "multi_modal_data" in prompt:
            tokens = vllm_soft_tokens(*next(images).size, do_resize=kwargs.get("do_resize", True))
            out += [_OPEN, *[_SOFT] * tokens, _CLOSE]
        else:
            out.append(token)
    return out


@pytest.fixture
def expand():
    return expand_images


@pytest.fixture
def soft_tokens():
    return vllm_soft_tokens


class FakeEngine:
    """Answers every question with fixed logprobs, and gives back the prompt ids the way vLLM
    does: images expanded (`expand=False` returns them as sent)."""

    def __init__(self, fail=None, expand=True):
        self.fail = fail
        self.expand = expand
        self.calls: list[tuple[dict, object]] = []
        self.healthy = True
        self.shut = False

    async def generate(self, prompt, params, request_id):
        self.calls.append((prompt, params))
        if self.fail:
            raise self.fail
        logprobs = {
            token: SimpleNamespace(logprob=-float(index))
            for index, token in enumerate(params.allowed_token_ids)
        }
        choice = SimpleNamespace(logprobs=[logprobs])
        yield SimpleNamespace(
            prompt_token_ids=expand_images(prompt) if self.expand else prompt["prompt_token_ids"],
            outputs=[choice],
            num_cached_tokens=7,
        )

    async def check_health(self):
        if not self.healthy:
            raise RuntimeError("EngineDeadError")

    def shutdown(self):
        self.shut = True


@pytest.fixture
def server(checkpoint):
    def make(*flags, path=checkpoint, **engine_kwargs):
        config = settings(parser().parse_args(["serve", path, *flags]))
        engine = FakeEngine(**engine_kwargs)
        app = build_app(config, lambda: engine)
        return SimpleNamespace(app=app, client=TestClient(app), engine=engine, settings=config)

    return make
