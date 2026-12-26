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


# ---------------------------------------------------------------- outputs


def _tree(path):
    """Every file under `path`, with its bytes or link target."""
    out = {}
    for d, _, files in os.walk(path):
        for f in files:
            full = os.path.join(d, f)
            link = os.path.islink(full)
            size = os.lstat(full).st_size
            out[os.path.relpath(full, path)] = os.readlink(full) if link else size
    return out


CPTC = ["--depth", "8", "--table-samples", "8192", "--table-rounds", "1", "--device", "cpu"]


@pytest.fixture(scope="module")
def shard(checkpoint, tmp_path_factory):
    """A finished `cptc` checkpoint of decoder layer 0, K=4."""
    out = str(tmp_path_factory.mktemp("shard") / "k4")
    args = ["cptc", checkpoint, out, "--layers", "0:1", *CPTC]
    res = CliRunner().invoke(quantize.app, args)
    assert res.exit_code == 0, res.output
    return out


WRITERS = {
    "cptc": lambda ck, shard, out: ["cptc", ck, out, *CPTC],
    "gptq": lambda ck, shard, out: ["gptq", ck, out, "--hessians", "none", "--device", "cpu"],
    "fp8": lambda ck, shard, out: ["fp8", ck, out],
    "merge": lambda ck, shard, out: ["merge", out, shard],
    "mix": lambda ck, shard, out: ["mix", out, shard, "--skip", "q_proj"],
}


@pytest.mark.parametrize("writer", WRITERS)
def test_a_used_or_aliased_output_is_refused_before_any_work(
    writer, checkpoint, shard, tmp_path, monkeypatch
):
    def no_work(*args, **kwargs):
        raise AssertionError("work started before the output was admitted")

    monkeypatch.setattr(quantize, "load", no_work)
    monkeypatch.setattr(quantize, "publish", no_work)
    old = tmp_path / "old"  # another checkpoint's files, without a quant/ folder
    old.mkdir()
    (old / "model.safetensors").write_bytes(b"other weights")
    alias = tmp_path / "alias"
    alias.symlink_to(checkpoint)
    a_file = tmp_path / "file"
    a_file.write_text("x")
    before = _tree(checkpoint), _tree(shard), _tree(tmp_path)
    outs = [checkpoint, str(alias), os.path.join(checkpoint, "sub"), str(old), str(a_file)]
    if writer in ("merge", "mix"):
        outs.append(shard)
    for out in outs:
        res = CliRunner().invoke(quantize.app, WRITERS[writer](checkpoint, shard, out))
        assert res.exit_code == 2, (out, res.output, res.exception)
    assert (_tree(checkpoint), _tree(shard), _tree(tmp_path)) == before


@pytest.mark.parametrize("exists", [False, True])
def test_a_clean_output_holds_its_own_source(exists, checkpoint, tmp_path):
    out = tmp_path / "deep" / "fp8"
    if exists:
        out.mkdir(parents=True)
    res = CliRunner().invoke(quantize.app, ["fp8", checkpoint, str(out)])
    assert res.exit_code == 0, res.output
    assert os.listdir(out.parent) == ["fp8"]  # no partial directory left
    assert set(os.listdir(out)) == {*os.listdir(checkpoint), "quant"}
    for f in os.listdir(checkpoint):
        if f != core.config.FILENAME:
            assert os.path.realpath(out / f) == os.path.realpath(os.path.join(checkpoint, f))
    assert not (out / core.config.FILENAME).is_symlink()
    assert runtime.read_config(str(out))["source"] == checkpoint


def test_a_failed_write_leaves_no_output(checkpoint, tmp_path, monkeypatch):
    def full_disk(*args):
        raise OSError("no space left")

    monkeypatch.setattr(quantize, "write_quant", full_disk)
    res = CliRunner().invoke(quantize.app, ["fp8", checkpoint, str(tmp_path / "out")])
    assert isinstance(res.exception, OSError)
    assert os.listdir(tmp_path) == []


def test_options_the_loader_cannot_load_are_refused(checkpoint, tmp_path):
    """Each once wrote a checkpoint, or would have, that `StrandsDeciderModel.load` refuses."""
    codes = tmp_path / "codes.json"
    args = ["tables", str(codes), "--bits", "3", "--depth", "8", "--samples", "8192",
            "--rounds", "1", "--device", "cpu"]  # fmt: skip
    assert CliRunner().invoke(quantize.app, args).exit_code == 0
    swapped = tmp_path / "swapped.json"  # a K=3 table filed under K=4
    swapped.write_text(json.dumps({"4": json.loads(codes.read_text())["3"]}))
    out = str(tmp_path / "out")
    gptq = ["gptq", checkpoint, out, "--hessians", "none", "--device", "cpu"]
    cptc = ["cptc", checkpoint, out, *CPTC]
    for args, why in [
        ([*gptq, "--bits", "3"], "--bits is 4"),
        ([*gptq, "--group", "24"], "divides 128"),
        ([*gptq, "--group", "128"], "do not split"),  # the tiny model's 16-wide layers
        ([*cptc, "--layers", "9:12"], "no decoder layer"),
        ([*cptc, "--skip", "layers."], "no decoder layer"),
        ([*cptc, "--skip", "layers.7."], "matches no"),
        ([*cptc, "--bits-of", "layers.7.=3"], "matches no"),
        ([*cptc, "--bits-of", "layers.0."], "name=K"),
        ([*cptc, "--layers", "2"], "a:b"),
        ([*cptc, "--layers", "2:2"], "a:b"),
        ([*cptc, "--bits", "7"], "1 to 6 bits"),
        ([*cptc, "--sides", "both"], "two or in"),
        ([*cptc, "--tables", str(swapped)], "holds K=3"),
    ]:
        res = CliRunner().invoke(quantize.app, args, env={"COLUMNS": "400"})
        assert res.exit_code == 2, (args, res.output, res.exception)
        assert why in res.output, (args, res.output)
        assert not os.path.exists(out)


def test_hessians_of_two_runs_do_not_share_a_directory(checkpoint, tmp_path):
    rows, out = _rows(tmp_path / "rows.jsonl"), str(tmp_path / "h")

    def run(span, n, to=out):
        args = ["hessians", checkpoint, "--data", rows, "--out", to, "--n", n, "--layers", span,
                "--device", "cpu"]  # fmt: skip
        return CliRunner().invoke(quantize.app, args).exit_code

    assert run("0:1", "2") == 0
    assert run("1:2", "2") == 0  # the next range of the same run
    before = _tree(out)
    assert run("0:1", "3") == 2
    assert _tree(out) == before
    source = _tree(checkpoint)
    assert run("0:1", "2", to=os.path.join(checkpoint, "h")) == 2
    assert _tree(checkpoint) == source


# ---------------------------------------------------------------- joining


def test_mix_is_what_cptc_writes_with_bits_of_and_skip(checkpoint, tmp_path):
    from safetensors.torch import load_file

    codes = str(tmp_path / "codes.json")

    def run(*args):
        res = CliRunner().invoke(quantize.app, list(args))
        assert res.exit_code == 0, res.output

    run("tables", codes, "--bits", "4,3", "--depth", "8", "--samples", "8192", "--rounds", "1",
        "--device", "cpu")  # fmt: skip
    common = ["--depth", "8", "--tables", codes, "--device", "cpu"]
    paths = {k: str(tmp_path / k) for k in ("k3", "k4", "direct", "mixed")}
    run("cptc", checkpoint, paths["k3"], "--bits", "3", *common)
    run("cptc", checkpoint, paths["k4"], "--bits", "4", *common)
    run("cptc", checkpoint, paths["direct"], "--bits", "3", "--bits-of", "layers.1.=4",
        "--skip", "layers.0.,layers.3.", *common)  # fmt: skip
    run("mix", paths["mixed"], paths["k3"], "--other", paths["k4"], "--take", "layers.1.",
        "--skip", "layers.0.,layers.3.")  # fmt: skip
    a, b = (
        load_file(os.path.join(paths[k], "quant", "weights.safetensors"))
        for k in ("direct", "mixed")
    )
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    a, b = (runtime.read_config(paths[k]) for k in ("direct", "mixed"))
    for key in ("code_of", "codes", "table_effective_bits", "layer_error", "source"):
        assert a[key] == b[key], key
    assert sorted(a["skipped"]) == sorted(b["skipped"])
    assert set(a["code_of"].values()) == {"3", "4"}

    def probs(path):
        return _probs(load_decision_engine(path, device="cpu").evaluate(REQUEST).answers)

    assert torch.equal(probs(paths["direct"]), probs(paths["mixed"]))


def test_shards_of_different_k_merge_and_other_recipes_do_not(checkpoint, shard, tmp_path):
    def run(*args):
        return CliRunner().invoke(quantize.app, list(args))

    k3 = str(tmp_path / "k3")
    assert run("cptc", checkpoint, k3, "--layers", "1:2", "--bits", "3", *CPTC).exit_code == 0
    merged = str(tmp_path / "merged")
    res = run("merge", merged, shard, k3)
    assert res.exit_code == 0, res.output
    config = runtime.read_config(merged)
    assert set(config["codes"]) == {"3", "4"} and config["layer_range"] == "0:1+1:2"
    StrandsDeciderModel.load(merged)

    seed = str(tmp_path / "seed")
    args = ["cptc", checkpoint, seed, "--layers", "1:2", "--seed", "1", *CPTC]
    assert run(*args).exit_code == 0
    fp8 = str(tmp_path / "fp8")
    assert run("fp8", checkpoint, fp8).exit_code == 0
    for other in (seed, fp8, shard):
        res = run("merge", str(tmp_path / "no"), shard, other)
        assert res.exit_code == 2, res.output
    assert not (tmp_path / "no").exists()


def _invoke(*args):
    return CliRunner().invoke(quantize.app, list(args), env={"COLUMNS": "400"})


def _made(*args):
    res = _invoke(*args)
    assert res.exit_code == 0, (args, res.output, res.exception)


def _refused(why, out, *args):
    res = _invoke(*args)
    assert res.exit_code == 2, (args, res.output, res.exception)
    assert why in res.output, (args, res.output)
    assert not os.path.exists(out)


def _weight(path, name):
    model = StrandsDeciderModel.load(path, quant_mode="dequantized")
    return model.torso.get_submodule(name).weight


def test_shards_merge_only_with_one_table_per_k(checkpoint, shard, tmp_path):
    """A later shard's K=4 table must be the earlier one's, also when the first shard has none."""
    k3, same, other = (str(tmp_path / n) for n in ("k3", "same", "other"))
    _made("cptc", checkpoint, k3, "--layers", "1:2", "--bits", "3", *CPTC)
    _made("cptc", checkpoint, same, "--layers", "2:3", *CPTC)
    _made("cptc", checkpoint, other, "--layers", "2:3", *CPTC, "--table-rounds", "2")
    tables = [runtime.read_config(p)["codes"]["4"] for p in (shard, same, other)]
    assert tables[0] == tables[1] != tables[2]

    no = str(tmp_path / "no")
    for order in ([k3, shard, other], [k3, other, shard], [shard, k3, other]):
        _refused("K=4 table is not the one in", no, "merge", no, *order)

    merged = str(tmp_path / "merged")
    _made("merge", merged, k3, shard, same)
    for path, i in ((shard, 0), (k3, 1), (same, 2)):
        name = f"layers.{i}.self_attn.q_proj"
        assert torch.equal(_weight(merged, name), _weight(path, name))


def _with_other_readout(source, to):
    shutil.copytree(source, to)
    save_file({"weight": torch.zeros(len(core.CODES), 64).bfloat16()}, to / "readout.safetensors")
    return str(to)


def test_a_moved_source_joins_and_another_checkpoint_does_not(checkpoint, tmp_path):
    first, moved = tmp_path / "first", tmp_path / "moved"
    shutil.copytree(checkpoint, first)
    parts = [str(tmp_path / "a"), str(tmp_path / "b")]
    for part, span in zip(parts, ("0:1", "1:2"), strict=True):
        _made("cptc", str(first), part, "--layers", span, *CPTC)
    head = StrandsDeciderModel.load(parts[0]).head.proj.weight
    first.rename(moved)
    # A download's own files and a refitted temperature do not make it another checkpoint.
    (moved / "README.md").write_text("a card")
    (moved / ".gitattributes").write_text("x")
    settings = json.loads((moved / core.config.FILENAME).read_text())
    (moved / core.config.FILENAME).write_text(json.dumps({**settings, "temperature": 1.1}))

    no, mix = str(tmp_path / "no"), ["--skip", "q_proj"]
    _refused("not a checkpoint directory", no, "mix", no, parts[0], *mix)
    mixed = str(tmp_path / "mixed")
    _made("mix", mixed, parts[0], *mix, "--source", str(moved))
    assert runtime.read_config(mixed)["source"] == str(moved)
    assert torch.equal(StrandsDeciderModel.load(mixed).head.proj.weight, head)
    name = "layers.0.self_attn.o_proj"
    shutil.copytree(moved, first)  # part a's links resolve again
    assert torch.equal(_weight(mixed, name), _weight(parts[0], name))
    shutil.rmtree(first)

    # Same shapes, another readout; then other settings.
    wrong = _with_other_readout(moved, tmp_path / "wrong")
    _refused("is not the checkpoint that", no, "mix", no, parts[0], *mix, "--source", wrong)
    renamed = tmp_path / "renamed"
    shutil.copytree(moved, renamed)
    (renamed / core.config.FILENAME).write_text(json.dumps({**settings, "pooling": "mean"}))
    args = ["mix", no, parts[0], *mix, "--source", str(renamed)]
    _refused("is not the checkpoint that", no, *args)

    # Another checkpoint at the recorded path, with no --source to look at.
    _with_other_readout(moved, first)
    _refused("is not the checkpoint that", no, "merge", no, *parts)
    _refused("is not the checkpoint that", no, "mix", no, parts[0], *mix)
    # Shards of the two checkpoints that have been at that path.
    late = str(tmp_path / "late")
    _made("cptc", str(first), late, "--layers", "1:2", *CPTC)
    assert runtime.read_config(late)["source"] == runtime.read_config(parts[0])["source"]
    _refused("(source_digest)", no, "merge", no, parts[0], late)

    # An output that records no digest proves nothing about its source.
    path = os.path.join(parts[0], "quant", "quant.json")
    config = runtime.read_config(parts[0])
    del config["source_digest"]
    with open(path, "w") as fh:
        json.dump(config, fh)
    args = ["mix", no, parts[0], *mix, "--source", str(moved)]
    _refused("does not record its source", no, *args)


def test_a_source_changed_while_encoding_is_not_published(checkpoint, tmp_path, monkeypatch):
    source = tmp_path / "source"
    shutil.copytree(checkpoint, source)
    load = quantize.load

    def load_then_change(path, device):
        model = load(path, device)
        save_file({"weight": torch.zeros(len(core.CODES), 64).bfloat16()},
                  source / "readout.safetensors")  # fmt: skip
        return model

    monkeypatch.setattr(quantize, "load", load_then_change)
    out = str(tmp_path / "out")
    _refused("is not the checkpoint that", out, "fp8", str(source), out)


def test_sensitivity_refuses_a_variant_of_another_checkpoint(checkpoint, shard, tmp_path):
    import quant_bench

    wrong = _with_other_readout(checkpoint, tmp_path / "wrong")
    out = str(tmp_path / "out.json")
    res = CliRunner().invoke(quant_bench.app, ["sensitivity", wrong, shard, "--out", out])
    assert res.exit_code == 2, (res.output, res.exception)
    assert not os.path.exists(out)


def test_hessians_are_known_by_content(checkpoint, tmp_path):
    """They may move, but not be another run's or another checkpoint's at the same path."""
    rows, h = _rows(tmp_path / "rows.jsonl"), str(tmp_path / "h")
    collect = ["--data", rows, "--out", h, "--n", "2", "--layers", "0:2", "--device", "cpu"]
    a, b, c = (str(tmp_path / n) for n in "abc")
    _made("hessians", checkpoint, *collect)
    _made("cptc", checkpoint, a, "--layers", "0:1", "--hessians", h, *CPTC)
    moved = str(tmp_path / "moved")
    os.rename(h, moved)
    _made("cptc", checkpoint, b, "--layers", "1:2", "--hessians", moved, *CPTC)
    _made("merge", str(tmp_path / "ab"), a, b)

    no = str(tmp_path / "no")
    os.mkdir(h)
    _refused("no finished Hessians", no, "cptc", checkpoint, no, "--hessians", h, *CPTC)
    os.rmdir(h)
    with open(rows, "a") as fh:  # the same path, other rows
        fh.write(open(rows).readline())
    res = _invoke("hessians", checkpoint, *collect[:3], moved, *collect[4:])
    assert res.exit_code == 2 and "another run" in res.output, res.output
    _made("hessians", checkpoint, *collect)
    _made("cptc", checkpoint, c, "--layers", "1:2", "--hessians", h, *CPTC)
    assert runtime.read_config(c)["hessians"] == runtime.read_config(a)["hessians"]
    _refused("(hessians_run)", no, "merge", no, a, c)

    wrong = _with_other_readout(checkpoint, tmp_path / "wrong")
    for args in (["cptc", wrong, no, *CPTC], ["gptq", wrong, no, "--group", "16"]):
        args += ["--hessians", h, "--device", "cpu"]
        _refused("does not hold the Hessians of this checkpoint", no, *args)
