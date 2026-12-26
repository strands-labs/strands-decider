"""training.quantize end to end on a tiny Gemma 4 model checkpoint: Hessians, CPTC, GPTQ, and
the quantized checkpoint served (load_decision_engine) and evaluated (StrandsDeciderModel) with
the same answers. CPU, a few seconds; needs Gemma 4's tokenizer (core_support.gemma4_file)."""

from __future__ import annotations

import json
import os
import shutil

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Gemma4Config"):
    pytest.skip("this transformers has no Gemma 4", allow_module_level=True)

from core_support import gemma4_file  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

from strands_decider import core, quant  # noqa: E402
from strands_decider.backends.transformers import load_backend  # noqa: E402
from strands_decider.core import Request  # noqa: E402
from strands_decider.decision import load_decision_engine  # noqa: E402
from strands_decider.modeling import HostEmbedding, StrandsDeciderModel  # noqa: E402
from strands_decider.quant import runtime  # noqa: E402
from training import quantize  # noqa: E402
from training.data.format import Example  # noqa: E402

LAYERS = ["sliding_attention", "full_attention"] * 2
PROCESSOR = {
    "chat_template": "x",
    "image_processor": {"patch_size": 16, "pooling_kernel_size": 3, "max_soft_tokens": 280},
    "image_seq_length": 280,
}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """A model checkpoint in the E4B file layout: two of its four layers KV-shared."""
    path = tmp_path_factory.mktemp("tiny")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(gemma4_file(name), path / name)
    vocab = transformers.PreTrainedTokenizerFast(tokenizer_file=str(path / "tokenizer.json"))
    text = dict(
        vocab_size=len(vocab), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, global_head_dim=32,
        layer_types=LAYERS, sliding_window=8, final_logit_softcapping=30.0,
        tie_word_embeddings=True, pad_token_id=0, max_position_embeddings=4096,
        hidden_size_per_layer_input=16, vocab_size_per_layer_input=len(vocab),
        num_kv_shared_layers=2,
    )  # fmt: skip
    vision = transformers.Gemma4VisionConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=2, head_dim=16,
    )  # fmt: skip
    cfg = transformers.Gemma4Config(text_config=text, vision_config=vision, audio_config=None)
    torch.manual_seed(0)
    transformers.Gemma4ForConditionalGeneration(cfg).to(torch.bfloat16).save_pretrained(path)
    (path / "processor_config.json").write_text(json.dumps(PROCESSOR))
    readout = (torch.randn(len(core.CODES), 64) * 0.5).bfloat16()
    save_file({"weight": readout}, str(path / "readout.safetensors"))
    ids = list(core.CODE_TOKEN_IDS)
    decision = {
        "interface": "strands-decider", "format_version": 1, "prompt": "strands-chat",
        "inputs": ["text"], "codes": list(core.CODES), "token_ids": ids, "temperature": 1.4,
        "final_logit_softcapping": 30.0, "attention_mode": "prefix_bidir", "pooling": "last",
        "max_length_validated": 4096,
        "provenance": {"base_model": "google/gemma-4-E4B-it", "base_revision": "0" * 40},
    }  # fmt: skip
    (path / core.config.FILENAME).write_text(json.dumps(decision))
    return str(path)


def _rows(path):
    rows = [
        Example(kind="noul", state=f"Item {i} costs {i * 3} dollars.", instructions="Is it cheap?",
                options=[["false", "no"], ["true", "yes"]], label=i % 2)
        for i in range(6)
    ]  # fmt: skip
    path.write_text("".join(r.to_json() + "\n" for r in rows))
    return str(path)


REQUEST = Request.model_validate(
    {
        "state": "The order shipped late and arrived damaged.",
        "questions": {
            "refund": {"type": "noul", "instructions": "Should the customer get a refund?"},
            "tone": {
                "type": "choice",
                "instructions": "Tone?",
                "criteria": {"calm": "", "angry": ""},
            },
        },
    }
)


def _probs(answers):
    out = []
    for a in answers.values():
        d = a.model_dump()
        out += [d["noul"]] if d["type"] == "noul" else list(d["probabilities"].values())
    return torch.tensor(out)


def test_used_linears_leave_out_what_kv_shared_layers_lack(checkpoint):
    model = StrandsDeciderModel.load(checkpoint)
    assert next(model.head.parameters()).dtype == torch.float32
    control = quantize.load(checkpoint, "cpu")
    assert next(control.head.parameters()).dtype == torch.bfloat16
    assert torch.equal(control.head.proj.weight.float(), model.head.proj.weight)
    # Quantizing keeps the per-layer embedding table off the GPU; the default load does not.
    assert isinstance(control.torso.embed_tokens_per_layer, HostEmbedding)
    assert not isinstance(model.torso.embed_tokens_per_layer, HostEmbedding)
    used = quantize.used_linears(model)
    assert used == runtime.decoder_linears(model.torso)
    for i in (2, 3):  # KV-shared: transformers builds no k_proj or v_proj
        assert f"layers.{i}.self_attn.q_proj" in used
        assert f"layers.{i}.self_attn.k_proj" not in used
    assert "layers.0.self_attn.k_proj" in used


def test_quantize_then_serve_and_evaluate(checkpoint, tmp_path):
    run = CliRunner().invoke
    rows = _rows(tmp_path / "rows.jsonl")
    hess = str(tmp_path / "hess")
    args = ["hessians", checkpoint, "--data", rows, "--out", hess, "--n", "4", "--device", "cpu"]
    assert run(quantize.app, args).exit_code == 0
    assert {f"layer{i}.safetensors" for i in range(4)} <= set(os.listdir(hess))

    out = {}
    out["cptc"] = str(tmp_path / "cptc")
    args = ["cptc", checkpoint, out["cptc"], "--bits", "4", "--depth", "8", "--hessians", hess,
            "--table-samples", "8192", "--table-rounds", "1", "--device", "cpu"]  # fmt: skip
    res = run(quantize.app, args)
    assert res.exit_code == 0, res.output
    out["gptq"] = str(tmp_path / "gptq")
    args = ["gptq", checkpoint, out["gptq"], "--hessians", hess, "--group", "16", "--device", "cpu"]
    res = run(quantize.app, args)
    assert res.exit_code == 0, res.output

    with pytest.raises(ValueError, match="already quantized"):
        load_backend(out["cptc"], device="cuda", quantization="4bit")
    base = load_decision_engine(checkpoint, device="cpu").evaluate(REQUEST)
    for fmt, path in out.items():
        assert quant.is_quantized(path)
        config = runtime.read_config(path)
        assert config["format"] == ("cptc" if fmt == "cptc" else "int")
        # the copy is calibratable: its decision_config.json is a file, the weights are links
        assert not os.path.islink(os.path.join(path, core.config.FILENAME))
        assert os.path.islink(os.path.join(path, "model.safetensors"))
        served = {}
        for mode in quant.MODES:
            engine = load_decision_engine(path, device="cpu", quant_mode=mode)
            layer = engine.backend.model.model.language_model.get_submodule(config["layers"][0])
            assert getattr(layer, "mode", None) == mode
            served[mode] = _probs(engine.evaluate(REQUEST).answers)
        assert torch.allclose(served["per-forward"], served["dequantized"], atol=2e-3)
        assert not torch.allclose(served["per-forward"], _probs(base.answers), atol=1e-6)
        model = StrandsDeciderModel.load(path)
        assert next(model.head.parameters()).dtype == torch.bfloat16
        assert model.head(torch.ones(1, 64), 2).dtype == torch.float32
        assert isinstance(
            model.torso.get_submodule(config["layers"][0]),
            (runtime.CPTCLinear, runtime.IntGroupLinear),
        )
        assert not isinstance(
            model.torso.embed_tokens, (runtime.CPTCLinear, runtime.IntGroupLinear)
        )


def test_hessians_of_a_layer_range_equal_the_whole_pass(checkpoint, tmp_path):
    """A range recomputes the blocks after it; layer 1's keys and values feed the shared ones."""
    from safetensors.torch import load_file

    rows = _rows(tmp_path / "rows.jsonl")
    for out, span in (("all", ""), ("part", "0:2")):
        args = ["hessians", checkpoint, "--data", rows, "--out", str(tmp_path / out), "--n", "4",
                "--device", "cpu", "--layers", span]  # fmt: skip
        res = CliRunner().invoke(quantize.app, args)
        assert res.exit_code == 0, res.output
    assert not (tmp_path / "part" / "layer2.safetensors").exists()
    for i in (0, 1):
        a, b = (load_file(tmp_path / d / f"layer{i}.safetensors") for d in ("all", "part"))
        assert a.keys() == b.keys()
        for k in a:
            assert a[k].abs().sum() > 0
            assert torch.allclose(a[k], b[k], rtol=1e-3, atol=float(a[k].abs().max()) * 1e-5), k


def test_shards_merge_to_the_unsharded_run(checkpoint, tmp_path):
    from safetensors.torch import load_file

    run = CliRunner().invoke
    codes = str(tmp_path / "codes.json")
    args = ["tables", codes, "--bits", "4", "--depth", "8", "--samples", "8192", "--rounds", "1",
            "--device", "cpu"]  # fmt: skip
    assert run(quantize.app, args).exit_code == 0
    common = ["--bits", "4", "--depth", "8", "--tables", codes, "--device", "cpu"]
    whole, parts = str(tmp_path / "whole"), [str(tmp_path / "a"), str(tmp_path / "b")]
    assert run(quantize.app, ["cptc", checkpoint, whole, *common]).exit_code == 0
    for part, span in zip(parts, ("0:2", "2:4"), strict=True):
        res = run(quantize.app, ["cptc", checkpoint, part, *common, "--layers", span])
        assert res.exit_code == 0, res.output
    merged = str(tmp_path / "merged")
    res = run(quantize.app, ["merge", merged, *parts])
    assert res.exit_code == 0, res.output
    a = load_file(os.path.join(whole, "quant", "weights.safetensors"))
    b = load_file(os.path.join(merged, "quant", "weights.safetensors"))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    layers = sorted(runtime.read_config(merged)["layers"])
    assert sorted(runtime.read_config(whole)["layers"]) == layers
    assert run(quantize.app, ["merge", str(tmp_path / "twice"), parts[0], parts[0]]).exit_code
