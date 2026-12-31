"""Quantize the decoder's linear layers of a decision checkpoint (training.export_v2, a released v2
model) and write a quantized copy of it.

    python -m training.quantize hessians <checkpoint> --data <rows.jsonl> --out <dir> [--n 2048]
    python -m training.quantize tables <codes.json> --bits 4,3 --depth 16
    python -m training.quantize cptc <checkpoint> <out> --bits 4 --depth 16 [--hessians <dir>]
        [--tables <codes.json>] [--layers a:b]
    python -m training.quantize merge <out> <shard> ...
    python -m training.quantize mix <out> <cptc-checkpoint> [--other <cptc-checkpoint> --take
        <layers>] [--skip <layers>]
    python -m training.quantize gptq <checkpoint> <out> --hessians <dir> [--bits 4 --group 128]
    python -m training.quantize fp8 <checkpoint> <out>

The output is the checkpoint's own files (linked, not copied) plus `quant/`
(strands_decider/quant/runtime.py), which `StrandsDeciderModel.load` and the serving backend read. Only nn.Linear layers
inside the decoder blocks are quantized: the readout, the norms and the embeddings keep their
bf16 weights. Layers the model never runs (k_proj and v_proj of the KV-shared layers) are left
out.

An output is a new or empty directory outside its source, and options the stored form cannot hold
are refused, both before any work starts. The finished checkpoint passes the loader's own check
and then takes its name in one step, so a failed or interrupted run leaves no output. It has
the source's temperature: `evaluation.quant_bench run --write-temperature` fits and installs its
own. That also holds for `mix` and `merge`, whatever temperatures their inputs have.

A checkpoint and a set of Hessians are known by content, not by path. Each output records its
source's digest (`source_digest`), and what is joined, or used with Hessians, must have the same
one, so a source may move but not change. Each `hessians` pass is one directory in `--out`, its
factors beside the record of the run they are from, and appears there only when it is finished.
A pass that no sequence reached holds no statistics: it is not written, and `cptc` and `gptq`
refuse one that is there.

Hessians (`hessians`): YAQA's Sketch B (Tseng et al., arXiv 2505.22988, Section 3.2.2), one round
of power iteration on the Fisher of the decision loss from identity factors. For each sequence s,
a label is sampled from the model's own answer distribution (the true Fisher, not the empirical
one), the loss is that label's negative log-likelihood, and each layer's weight gradient G_s
[m, n] gives H_I += G_s^T G_s / m and H_O += G_s G_s^T / n. GPTQ's input-side Hessian X^T X is
collected in the same pass. A model checkpoint's loss is its decision readout's, not next-token
prediction: these Hessians measure what moves the answers.

CPTC (`cptc`): the Random Hadamard Transform on both sides, one scale per matrix (RMS of W~ over
RMS of the table, times the loading factor 0.9 of the paper's recipe), then two-sided adaptive
rounding (YAQA) with the Hessians, LDLQ with the input side only, or nearest tiles without
them. Tables are generated once per (L, K) on Gaussian samples and stored with the checkpoint.
"""

from __future__ import annotations

import contextlib
import functools
import glob
import hashlib
import json
import os
import shutil
import time
import uuid
import zlib
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.utils.checkpoint
import transformers
import typer
from safetensors.torch import save_file

from strands_decider import core
from strands_decider.modeling import GEMMA4_CLASSES, StrandsDeciderModel
from strands_decider.quant import cptc, hadamard, rounding
from strands_decider.quant.runtime import (
    CONFIG_FILE,
    CPTC_FORMAT,
    QUANT_DIR,
    TILE,
    WEIGHTS_FILE,
    check,
    decoder_linears,
    pack_nibbles,
    read_config,
)

from .data.collate import CollatorConfig, SystemOneCollator
from .data.format import Example, read_jsonl

app = typer.Typer(help=__doc__.splitlines()[0], no_args_is_help=True)
LOADING = 0.9  # the paper's loading factor (Appendix C.5, scale_override)


def _layer_range(spec: str) -> tuple[int, int]:
    lo, colon, hi = spec.partition(":")
    try:
        first, last = int(lo or 0), int(hi or 10**9)
    except ValueError:
        first, last = 0, 0
    if (spec and not colon) or not 0 <= first < last:
        raise typer.BadParameter(f"--layers is a:b with a < b, not {spec!r}")
    return first, last


def _block(name: str) -> int:
    """The decoder block of layer `layers.<i>...`."""
    return int(name.split(".")[1])


def used_linears(torso: nn.Module) -> dict[str, nn.Linear]:
    """The decoder linears the torso built. A KV-shared layer of Gemma 4 builds no k_proj or
    v_proj (transformers 5.27); one that held them but never ran them would be left out too."""
    out = {}
    for name, lin in decoder_linears(torso).items():
        parent = torso.get_submodule(name.rpartition(".")[0])
        if getattr(parent, "is_kv_shared_layer", False) and name.endswith(("k_proj", "v_proj")):
            continue
        out[name] = lin
    return out


def source_linears(source: str) -> dict[str, nn.Linear]:
    """`used_linears` of checkpoint `source`, by the class that loads it but on the meta device:
    names, shapes and biases, without its weights."""
    config = transformers.AutoConfig.from_pretrained(source)
    if config.model_type not in GEMMA4_CLASSES:
        raise typer.BadParameter(f"{source} is not a Gemma 4 checkpoint ({config.model_type!r})")
    with torch.device("meta"):
        model = getattr(transformers, GEMMA4_CLASSES[config.model_type])(config)
    return used_linears(model.model.language_model)


def admit_output(out: str, *sources: str) -> None:
    """Refuse, before any work, an output that would mix with other files or change a source:
    `out` must be a new or empty directory that is not, and is not inside, a source."""
    real = os.path.realpath(out)
    for src in sources:
        held = os.path.realpath(src)
        if not os.path.isdir(held):
            raise typer.BadParameter(f"{src} is not a checkpoint directory on this machine")
        if os.path.commonpath([real, held]) == held:
            raise typer.BadParameter(f"{out} is in the source {src}: write to another directory")
    if os.path.exists(real) and (not os.path.isdir(real) or os.listdir(real)):
        raise typer.BadParameter(f"{out} is not an empty directory: write to a new one")


def _file_digest(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def source_digest(checkpoint: str) -> str:
    """sha256 of the content of `checkpoint`'s files, those an output links to: every weight,
    the readout and the tokenizer. Left out are the temperature, which calibration rewrites, and
    dotfiles and Markdown, which a download may add or drop."""
    if not os.path.isdir(checkpoint):
        raise typer.BadParameter(f"{checkpoint} is not a checkpoint directory on this machine")
    h = hashlib.sha256()
    for f in sorted(os.listdir(checkpoint)):
        path = os.path.join(checkpoint, f)
        if os.path.isdir(path) or f.startswith(".") or f.endswith(".md"):
            continue
        if f == core.config.FILENAME:
            with open(path, encoding="utf-8") as fh:
                settings = json.load(fh)
            settings.pop("temperature", None)
            digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        else:
            digest = _file_digest(path)
        h.update(f"{digest}  {f}\n".encode())
    return h.hexdigest()


def admit_source(source: str, config: dict[str, Any], where: str) -> None:
    """Refuse a `source` that is not the checkpoint that `config`, the quant.json of `where`,
    was made from."""
    want = config.get("source_digest")
    if want is None:
        raise typer.BadParameter(f"{where} does not record its source's digest: encode it again")
    if source_digest(source) != want:
        raise typer.BadParameter(f"{source} is not the checkpoint that {where} was made from")


def link_checkpoint(src: str, out: str) -> None:
    """Fill the new directory `out` with a link to each of `src`'s files and a copy of
    decision_config.json (which calibration rewrites)."""
    for f in os.listdir(src):
        if os.path.isdir(os.path.join(src, f)):
            continue
        dst = os.path.join(out, f)
        if f == core.config.FILENAME:
            shutil.copyfile(os.path.join(src, f), dst)
        else:
            os.symlink(os.path.realpath(os.path.join(src, f)), dst)


def write_quant(out: str, config: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
    d = os.path.join(out, QUANT_DIR)
    os.makedirs(d, exist_ok=True)
    if tensors:
        save_file(
            {k: v.contiguous().cpu() for k, v in tensors.items()}, os.path.join(d, WEIGHTS_FILE)
        )
    with open(os.path.join(d, CONFIG_FILE), "w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)
        fh.write("\n")


@contextlib.contextmanager
def _in_one_step(path: str) -> Iterator[str]:
    """A new directory beside `path` to fill, renamed to `path` at the end (which fails if `path`
    has filled up) or removed on an error. A killed process leaves only the hidden directory."""
    head, name = os.path.split(os.path.realpath(path))
    partial = os.path.join(head, f".{name}.{uuid.uuid4().hex}.partial")
    os.makedirs(partial)
    try:
        yield partial
        os.rename(partial, os.path.join(head, name))
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise


def publish(
    source: str,
    out: str,
    config: dict[str, Any],
    tensors: dict[str, torch.Tensor],
    shapes: Mapping[str, tuple[int, ...]],
) -> None:
    """Write `out`, the checkpoint `source` with this stored form, whole or not at all: checked as
    the loader checks it, built beside `out`, then renamed (which fails if `out` has filled up).
    `source` must still be what the layers were encoded from."""
    check(config, tensors, shapes, out)
    admit_output(out, source)
    admit_source(source, config, out)
    with _in_one_step(out) as partial:
        link_checkpoint(source, partial)
        write_quant(partial, config, tensors)


def _shapes(layers: dict[str, nn.Linear]) -> dict[str, tuple[int, ...]]:
    return {name: tuple(lin.weight.shape) for name, lin in layers.items()}


def _admit_layers(layers: dict[str, nn.Linear]) -> None:
    if not layers:
        raise typer.BadParameter("no decoder layer is left to quantize")
    biased = [name for name, lin in layers.items() if lin.bias is not None]
    if biased:
        raise typer.BadParameter(f"quantized layers have no bias: {biased[:5]}")


def load(checkpoint: str, device: str) -> StrandsDeciderModel:
    from strands_decider.quant.runtime import is_quantized

    if is_quantized(checkpoint):
        raise ValueError("quantization requires the original merged v2 checkpoint")
    # The per-layer embedding table is only looked up here; host memory leaves the GPU to H.
    model = StrandsDeciderModel.load(checkpoint, bf16_readout=True, host_embeddings=True)
    model.to(device).eval()  # both in place
    return model


# ---------------------------------------------------------------- Hessians


class _Taps:
    """Forward and backward hooks on the layers: each layer's per-sequence weight gradient
    G = dY^T X [m, n], folded into H_I, H_O and X^T X (float32) as the backward pass reaches it.
    The weights' own gradients are dropped as they arrive."""

    def __init__(self, layers: dict[str, nn.Linear]):
        self.x: dict[str, torch.Tensor] = {}
        self.h_in: dict[str, torch.Tensor] = {}
        self.h_out: dict[str, torch.Tensor] = {}
        self.xtx: dict[str, torch.Tensor] = {}
        self.handles: list[Any] = []
        for name, lin in layers.items():
            m, n = lin.weight.shape
            dev = lin.weight.device
            self.h_in[name] = torch.zeros(n, n, device=dev)
            self.h_out[name] = torch.zeros(m, m, device=dev)
            self.xtx[name] = torch.zeros(n, n, device=dev)
            self.handles.append(lin.register_forward_hook(self._fwd(name)))
            self.handles.append(lin.register_full_backward_hook(self._bwd(name)))
            self.handles.append(
                lin.weight.register_post_accumulate_grad_hook(lambda p: setattr(p, "grad", None))
            )
        self.tokens = 0

    def _fwd(self, name: str) -> Any:
        def hook(mod: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            self.x[name] = x
            self.xtx[name].addmm_(x.T, x)

        return hook

    def _bwd(self, name: str) -> Any:
        def hook(mod: nn.Module, gin: Any, gout: tuple[torch.Tensor, ...]) -> None:
            dy, x = gout[0].reshape(-1, gout[0].shape[-1]).float(), self.x.pop(name)
            m, n = dy.shape[1], x.shape[1]
            # G = dY^T X is this sequence's weight gradient [m, n]. Its rank is at most the
            # sequence length, so the products go through the [tokens, tokens] Gram matrices:
            # G^T G = X^T (dY dY^T) X and G G^T = dY^T (X X^T) dY.
            self.h_in[name].addmm_(x.T, (dy @ dy.T) @ x, alpha=1.0 / m)
            self.h_out[name].addmm_(dy.T, (x @ x.T) @ dy, alpha=1.0 / n)

        return hook

    def close(self) -> None:
        for h in self.handles:
            h.remove()


def _recompute(blocks: Iterable[nn.Module]) -> None:
    """Rerun these decoder blocks in the backward pass instead of storing their activations. Only
    for blocks without taps: a tapped layer's forward hook must see each sequence once."""
    for block in blocks:
        block.forward = functools.partial(
            torch.utils.checkpoint.checkpoint, block.forward, use_reentrant=False
        )


# What makes two passes one run, in the PASS_FILE of each.
RUN = ("source_digest", "data_digest", "requested", "seed")
PASS_FILE = "pass.json"


def _passes(path: str) -> dict[str, dict[str, Any]]:
    """The finished passes in `path`: the PASS_FILE of each, by its directory."""
    found = {}
    for f in sorted(glob.glob(os.path.join(glob.escape(path), "blocks-*", PASS_FILE))):
        with open(f, encoding="utf-8") as fh:
            found[os.path.dirname(f)] = json.load(fh)
    return found


def admit_pass(out: str, name: str, checkpoint: str, run: dict[str, Any]) -> None:
    """Passes over `--layers` ranges share `out`; refuse one that is in the checkpoint, holds
    another run's factors, or already holds this pass."""
    if os.path.commonpath([os.path.realpath(out), os.path.realpath(checkpoint)]) == (
        os.path.realpath(checkpoint)
    ):
        raise typer.BadParameter(f"{out} is in the checkpoint: write to another directory")
    for path, meta in _passes(out).items():
        if any(meta.get(k) != run[k] for k in RUN):
            raise typer.BadParameter(f"{out} holds the Hessians of another run ({path})")
    if os.path.exists(os.path.join(out, name)):
        raise typer.BadParameter(f"{out} already holds the pass {name}")


@contextlib.contextmanager
def _tf32() -> Iterator[None]:
    """TF32 matrix products, for the call only: the setting is the whole process's."""
    before = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(before)


@app.command("hessians")
@_tf32()  # its error is far below the 1% damping that rounding adds to H
def hessians_cmd(
    checkpoint: str = typer.Argument(...),
    data: str = typer.Option(..., "--data", help="Rows (training Examples) to collect over."),
    out: str = typer.Option(..., "--out"),
    n: int = typer.Option(2048, "--n", min=1, help="Sequences (one question each)."),
    layers_range: str = typer.Option(
        "", "--layers", help="a:b, the decoder layer indices of this pass."
    ),
    seed: int = typer.Option(0, "--seed"),
    device: str = typer.Option("cuda", "--device"),
) -> None:
    """Collect Sketch-B Hessians (and X^T X for GPTQ) of the used decoder linears, into one
    file per decoder layer in the pass's own directory of `--out`. A pass over `--layers a:b`
    holds only those layers' factors; every pass sees the same sequences and the same sampled
    labels."""
    import random

    first, last = _layer_range(layers_range)
    name = f"blocks-{first}-{min(last, 10**4)}"

    def this_run() -> dict[str, Any]:
        return {
            "source_digest": source_digest(checkpoint),
            "data_digest": _file_digest(data),
            "requested": n,
            "seed": seed,
        }

    run = this_run()
    admit_pass(out, name, checkpoint, run)
    examples: list[Example] = list(read_jsonl(data))
    if not examples:
        raise typer.BadParameter(f"{data} holds no rows")
    random.Random(seed).shuffle(examples)
    examples = examples[:n]
    model = load(checkpoint, device)
    for p in model.parameters():
        p.requires_grad_(False)
    layers = {k: v for k, v in used_linears(model.torso).items() if first <= _block(k) < last}
    _admit_layers(layers)
    for lin in layers.values():  # the hooks need a graph through every layer's input
        lin.weight.requires_grad_(True)
    coll = SystemOneCollator(
        model.tokenizer,
        CollatorConfig(max_length=model.config.max_length, render="strands-chat"),
        train=False,
    )
    taps = _Taps(layers)
    _recompute(list(model.torso.get_submodule("layers").children())[last:])
    gen = torch.Generator(device=device).manual_seed(seed)
    t0, done, refusal = time.time(), 0, ""
    for ex in examples:
        try:
            batch = coll([ex])
        except ValueError as exc:
            refusal = str(exc)
            continue
        batch = {k: v.to(device) for k, v in batch.items()}
        out_ = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            n_slots=batch["n_slots"],
            **({"prefix_end": batch["prefix_end"]} if "prefix_end" in batch else {}),
            temperature=1.0,
        )
        lp = out_["log_probs"][0, : int(batch["n_slots"][0])]
        y = torch.multinomial(lp.detach().exp().float(), 1, generator=gen)  # the true Fisher
        (-lp[y].sum()).backward()
        taps.tokens += int(batch["attention_mask"].sum())
        done += 1
        if done % 128 == 0:
            print(f"[hessians] {done}/{len(examples)} {time.time() - t0:.0f}s", flush=True)
    taps.close()
    if not done:
        raise typer.BadParameter(
            f"none of the {len(examples)} sequences drawn from {data} is usable: {refusal}"
        )
    by_index: dict[int, list[str]] = {}
    for layer in layers:
        by_index.setdefault(_block(layer), []).append(layer)
    meta = {
        "checkpoint": checkpoint,
        "data": data,
        **run,
        "layers": layers_range or "all",
        "blocks": sorted(by_index),
        "sequences": done,
        "tokens": taps.tokens,
        "sketch": "B",
        "loss": "decision readout NLL of a label sampled from the model (true Fisher)",
        "seconds": round(time.time() - t0),
    }
    # The pass took minutes: its inputs, and what `out` holds, may have changed since the start.
    if this_run() != run:
        raise typer.BadParameter("the checkpoint or the data changed during the pass")
    admit_pass(out, name, checkpoint, run)
    with _in_one_step(os.path.join(out, name)) as partial:
        for idx, names in by_index.items():
            # Scaled in place, then moved off the device: the factors fill it, a second copy may
            # not fit.
            t = {}
            for layer in names:
                t[f"{layer}.h_in"] = taps.h_in.pop(layer).div_(done).cpu()
                t[f"{layer}.h_out"] = taps.h_out.pop(layer).div_(done).cpu()
                t[f"{layer}.xtx"] = taps.xtx.pop(layer).div_(max(taps.tokens, 1)).cpu()
            save_file(t, os.path.join(partial, f"layer{idx}.safetensors"))
        with open(os.path.join(partial, PASS_FILE), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
    print(json.dumps(meta))


class Hessians:
    """The factors that `hessians` collected, read one tensor at a time. Each decoder block's are
    those of a finished pass, all of one `run` over the checkpoint with digest `source`. The files
    are opened here: what later happens in `path` does not change what is read."""

    def __init__(self, path: str, source: str):
        from safetensors import safe_open

        self.path = path
        passes = _passes(path)
        runs = [{k: m.get(k) for k in RUN} for m in passes.values()]
        if not runs:
            raise typer.BadParameter(f"{path} holds no finished Hessians")
        self.run = runs[0]
        if any(r != self.run for r in runs):
            raise typer.BadParameter(f"{path} holds the Hessians of more than one run")
        if self.run["source_digest"] != source:
            raise typer.BadParameter(f"{path} does not hold the Hessians of this checkpoint")
        self._open: dict[int, Any] = {}
        for held, meta in passes.items():
            if meta.get("sequences", 0) < 1:
                raise typer.BadParameter(
                    f"{held} was collected over no sequences: collect it again"
                )
            for idx in meta["blocks"]:
                if idx not in self._open:
                    f = os.path.join(held, f"layer{idx}.safetensors")
                    self._open[idx] = safe_open(f, framework="pt")

    def admit(self, names: Iterable[str]) -> None:
        """Refuse, before any rounding, layers that no finished pass covers."""
        if lacking := sorted({_block(n) for n in names} - set(self._open)):
            raise typer.BadParameter(
                f"{self.path} holds no finished Hessians of decoder blocks {lacking}"
            )

    def get_tensor(self, key: str) -> torch.Tensor:
        t: torch.Tensor = self._open[_block(key)].get_tensor(key)
        return t


# ---------------------------------------------------------------- CPTC


def _matcher(option: str, spec: str, names: Iterable[str]) -> list[str]:
    """The comma-separated layer-name substrings of `spec`; each must match some layer."""
    parts = [p for p in spec.split(",") if p]
    names = list(names)
    for p in parts:
        if not any(p in n for n in names):
            raise typer.BadParameter(f"{option} {p!r} matches no quantizable decoder layer")
    return parts


def _bits_of(spec: str) -> dict[str, int]:
    try:
        return {s: int(k) for s, k in (kv.split("=") for kv in spec.split(",") if kv)}
    except ValueError as exc:
        raise typer.BadParameter(f"--bits-of is name=K,..., not {spec!r}") from exc


def _stored_tables(path: str | None, depth: int) -> dict[int, tuple[cptc.Code, float]]:
    """The codes of a `tables` file by K, each checked to be the K it is filed under."""
    if path is None:
        return {}
    with open(path, encoding="utf-8") as fh:
        stored = json.load(fh)
    out = {}
    for key, entry in stored.items():
        code = cptc.Code.from_dict(entry["code"])
        if str(code.bits) != key or code.depth != depth:
            raise typer.BadParameter(
                f"{path}: K={key} holds K={code.bits}, L={code.depth}, not K={key}, L={depth}"
            )
        out[code.bits] = code, float(entry["effective_bits"])
    return out


def make_code(
    bits: int, depth: int, *, samples: int, rounds: int, device: str
) -> tuple[cptc.Code, float]:
    damped = max(rounds // 3, 1)
    return cptc.generate_table(
        depth,
        bits,
        samples=samples,
        rounds=rounds,
        damped=damped,
        device=device,
        compiled=device.startswith("cuda"),
    )


def _signs(name: str, rows: int, cols: int, seed: int, device: str) -> tuple[torch.Tensor, ...]:
    """The RHT sign vectors of layer `name`: a function of the name and the seed only, so a
    layer gets the same signs in any shard."""
    gen = torch.Generator().manual_seed(seed * 1_000_003 + zlib.crc32(name.encode()))
    return hadamard.signs(cols, gen).to(device), hadamard.signs(rows, gen).to(device)


@app.command("tables")
def tables_cmd(
    out: str = typer.Argument(..., help="A JSON file for the codes."),
    bits: str = typer.Option("4,3", "--bits", help="Comma-separated K."),
    depth: int = typer.Option(16, "--depth"),
    samples: int = typer.Option(1 << 20, "--samples", min=cptc.BLOCK),
    rounds: int = typer.Option(12, "--rounds", min=1),
    device: str = typer.Option("cuda", "--device"),
) -> None:
    """Generate CPTC tables once, for `cptc --tables`: every shard then codes with the same one."""
    result: dict[str, Any] = {}
    for k in (int(b) for b in bits.split(",")):
        t0 = time.time()
        code, kb = make_code(k, depth, samples=samples, rounds=rounds, device=device)
        result[str(k)] = {"code": code.to_dict(), "effective_bits": kb}
        print(f"[tables] L={depth} K={k}: {kb:.3f} effective bits, {time.time() - t0:.0f}s")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh)


@app.command("cptc")
def cptc_cmd(
    checkpoint: str = typer.Argument(...),
    out: str = typer.Argument(...),
    bits: int = typer.Option(4, "--bits"),
    depth: int = typer.Option(16, "--depth"),
    hessians: str | None = typer.Option(
        None, "--hessians", help="From `hessians`; none: nearest tiles."
    ),
    sides: str = typer.Option("two", "--sides", help="two (YAQA) | in (LDLQ)."),
    skip: str = typer.Option(
        "", "--skip", help="Comma-separated layer-name substrings to keep in bf16."
    ),
    bits_of: str = typer.Option("", "--bits-of", help="name-substring=K,... per-layer overrides."),
    table_samples: int = typer.Option(1 << 20, "--table-samples", min=cptc.BLOCK),
    table_rounds: int = typer.Option(12, "--table-rounds", min=1),
    tables: str | None = typer.Option(None, "--tables", help="From `tables`; else generated."),
    layers_range: str = typer.Option("", "--layers", help="a:b, the decoder layers of a shard."),
    seed: int = typer.Option(0, "--seed", help="The RHT sign vectors."),
    group_tiles: int = typer.Option(
        1 << 13, "--group-tiles", min=1, help="Tiles per encoder call."
    ),
    group_layers: int = typer.Option(
        1,
        "--group-layers",
        min=1,
        help="Decoder layers rounded together: more memory, fewer calls.",
    ),
    device: str = typer.Option("cuda", "--device"),
) -> None:
    """CPTC: RHT, one scale per matrix, adaptive rounding, K bits per value. A `--layers` shard
    writes only its layers; `merge` joins shards into one checkpoint."""
    t0 = time.time()
    admit_output(out, checkpoint)
    first, last = _layer_range(layers_range)
    if sides not in ("two", "in"):
        raise typer.BadParameter(f"--sides is two or in, not {sides!r}")
    overrides = _bits_of(bits_of)
    for k in {bits, *overrides.values()}:
        try:
            cptc.coefficients(depth, k)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
    stored = _stored_tables(tables, depth)
    digest = source_digest(checkpoint)
    hs = None if hessians is None else Hessians(hessians, digest)
    model = load(checkpoint, device)
    every = used_linears(model.torso)
    skips = _matcher("--skip", skip, every)
    _matcher("--bits-of", ",".join(overrides), every)
    layers = {n: m for n, m in every.items() if first <= _block(n) < last}
    skipped = [n for n in layers if any(s in n for s in skips)]
    layers = {n: m for n, m in layers.items() if n not in skipped}
    _admit_layers(layers)
    if hs is not None:
        hs.admit(layers)
    names, shapes = list(layers), _shapes(layers)
    for name, (rows, cols) in shapes.items():
        try:
            hadamard.split(rows), hadamard.split(cols)
        except ValueError as exc:
            raise typer.BadParameter(f"{name}: {exc}") from exc
        if rows % TILE or cols % TILE:
            raise typer.BadParameter(
                f"{name}: {rows} x {cols} is not made of {TILE} x {TILE} tiles"
            )
    k_of = {n: next((k for s, k in overrides.items() if s in n), bits) for n in names}
    codes: dict[int, cptc.Code] = {}
    table_bits: dict[int, float] = {}
    for k in sorted(set(k_of.values())):
        codes[k], table_bits[k] = stored.get(k) or make_code(
            k, depth, samples=table_samples, rounds=table_rounds, device=device
        )
        print(f"[cptc] table L={depth} K={k}: {table_bits[k]:.3f} effective bits", flush=True)
    tensors: dict[str, torch.Tensor] = {}
    report: dict[str, Any] = {}
    for k in sorted(codes):
        code = codes[k]
        states = code.states(device)

        def quantizer(
            tiles: torch.Tensor, code: cptc.Code = code, states: torch.Tensor = states
        ) -> tuple[torch.Tensor, torch.Tensor]:
            outs, vals = [], []
            for i in range(0, len(tiles), group_tiles):
                part = tiles[i : i + group_tiles]
                codes_ = cptc.encode(part, code, states=states, compiled=device.startswith("cuda"))
                w = cptc.pack(codes_, code.bits)
                outs.append(w)
                vals.append(cptc.decode(w, code))
            return torch.cat(outs), torch.cat(vals)

        group = [n for n in names if k_of[n] == k]
        # `group_layers` layers at a time: their matrices round together, a quantizer call per step.
        by_layer: dict[int, list[str]] = {}
        for n in group:
            by_layer.setdefault(_block(n) // group_layers, []).append(n)
        rms_table = float(code.table.double().square().mean().sqrt())
        for idx, members in by_layer.items():
            jobs = []
            for name in members:
                w = layers[name].weight.detach().to(device).float()
                rows, cols = w.shape
                s_in, s_out = _signs(name, rows, cols, seed, device)
                wr = hadamard.rotate(w, s_out, s_in)
                scale = float(wr.square().mean().sqrt()) / (rms_table * LOADING)
                h_in = h_out = None
                if hs is not None:
                    h_in = hadamard.rotate_hessian(
                        hs.get_tensor(f"{name}.h_in").to(device).double(), s_in
                    )
                    if sides == "two":
                        h_out = hadamard.rotate_hessian(
                            hs.get_tensor(f"{name}.h_out").to(device).double(), s_out
                        )
                jobs.append(
                    (name, w, wr, s_in, s_out, scale, rounding.Rounding(wr / scale, h_in, h_out))
                )
            rounding.round_many([j[-1] for j in jobs], quantizer)
            for name, w, _wr, s_in, s_out, scale, r in jobs:
                assert r.payload is not None
                hat = hadamard.unrotate(r.hat * scale, s_out, s_in)
                rel = float((hat - w).square().sum() / w.square().sum())
                report[name] = {"bits": k, "rel_mse": rel}
                words = r.payload.reshape(-1, r.payload.shape[-1])
                tensors[f"{name}.words"] = words.to(torch.int32)
                tensors[f"{name}.s_in"] = s_in.to(torch.int8)
                tensors[f"{name}.s_out"] = s_out.to(torch.int8)
                tensors[f"{name}.scale"] = torch.tensor(scale, dtype=torch.float32)
                r.release()
            print(
                f"[cptc] layers {idx * group_layers}+{group_layers}: {len(members)} matrices, "
                f"{time.time() - t0:.0f}s",
                flush=True,
            )
    config = {
        "format": "cptc",
        "format_version": CPTC_FORMAT,
        "layers": names,
        "skipped": skipped,
        "code_of": {n: str(k_of[n]) for n in names},
        "codes": {str(k): c.to_dict() for k, c in codes.items()},
        "table_effective_bits": {str(k): v for k, v in table_bits.items()},
        "rounding": ("yaqa" if sides == "two" else "ldlq") if hessians else "nearest",
        "hessians": hessians,
        "hessians_run": None if hs is None else hs.run,
        "loading": LOADING,
        "seed": seed,
        "layer_range": layers_range or "all",
        "source": os.path.abspath(checkpoint),
        "source_digest": digest,
        "seconds": round(time.time() - t0),
        "layer_error": report,
    }
    publish(checkpoint, out, config, tensors, shapes)
    print(
        json.dumps(
            {
                k: v
                for k, v in config.items()
                if k not in ("layers", "layer_error", "codes", "code_of")
            }
        )
    )


# ---------------------------------------------------------------- joining CPTC checkpoints

# What CPTC checkpoints must share for their layers to go into one; so must the table of each K.
SAME = (
    "format", "format_version", "source_digest", "seed", "rounding", "hessians_run", "loading"
)  # fmt: skip


def _same_run(paths: list[str]) -> list[dict[str, Any]]:
    configs = [read_config(p) for p in paths]
    tables: dict[str, tuple[str, dict[str, Any]]] = {}  # by K: the first input to hold one
    for p, c in zip(paths, configs, strict=True):
        if c["format"] != "cptc":
            raise typer.BadParameter(f"{p}: {c['format']}, not cptc")
        if c.get("source_digest") is None:
            raise typer.BadParameter(f"{p} does not record its source's digest: encode it again")
        if differ := [k for k in SAME if c.get(k) != configs[0].get(k)]:
            raise typer.BadParameter(
                f"{p}: not made by the same recipe as {paths[0]} ({', '.join(differ)})"
            )
        for k, code in c["codes"].items():
            holder, table = tables.setdefault(k, (p, code))
            if code != table:
                raise typer.BadParameter(f"{p}: its K={k} table is not the one in {holder}")
    return configs


def _join(
    out: str, source: str, parts: list[tuple[str, dict[str, Any], list[str]]], **extra: Any
) -> None:
    """Publish the named layers of each (path, quant.json) as one checkpoint. The inputs passed
    `_same_run`: they agree on the source and on the table of each K. Each must hold layers that
    `source` has, in the shapes it has them: an input's own tensors do not vouch for that."""
    from safetensors import safe_open

    names = [n for _, _, take in parts for n in take]
    if not names:
        raise typer.BadParameter("no decoder layer is left quantized")
    layers = source_linears(source)
    for path, _, take in parts:
        if unknown := [n for n in take if n not in layers]:
            raise typer.BadParameter(
                f"{path} holds layers that {source} does not have to quantize: {unknown[:5]}"
            )
    layers = {n: layers[n] for n in names}
    _admit_layers(layers)
    shapes = _shapes(layers)
    tensors: dict[str, torch.Tensor] = {}
    for path, c, take in parts:
        wanted = [f"{n}.{suffix}" for n in take for suffix in ("words", "s_in", "s_out", "scale")]
        with safe_open(os.path.join(path, QUANT_DIR, WEIGHTS_FILE), framework="pt") as f:
            held = set(f.keys())
            tensors |= {k: f.get_tensor(k) for k in wanted if k in held}
        try:
            check({**c, "layers": take}, tensors, shapes, path)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
    code_of = {n: c["code_of"][n] for _, c, take in parts for n in take}
    used = set(code_of.values())
    config = {
        **parts[0][1],
        "layers": names,
        "code_of": code_of,
        "codes": {k: v for _, c, _ in parts for k, v in c["codes"].items() if k in used},
        "table_effective_bits": {
            k: v for _, c, _ in parts for k, v in c["table_effective_bits"].items() if k in used
        },
        "layer_error": {n: c["layer_error"][n] for _, c, take in parts for n in take},
        "source": os.path.abspath(source),
        **extra,
    }
    publish(source, out, config, tensors, shapes)


@app.command("merge")
def merge_cmd(
    out: str = typer.Argument(..., help="The merged checkpoint."),
    shards: list[str] = typer.Argument(..., help="`cptc --layers` outputs of one checkpoint."),
) -> None:
    """Join CPTC shards (the same source, tables and seed; disjoint layers) into one checkpoint."""
    configs = _same_run(shards)
    source = configs[0]["source"]
    admit_output(out, source, *shards)
    names = [n for c in configs for n in c["layers"]]
    if len(set(names)) != len(names):
        raise typer.BadParameter("shards overlap")
    ranges = [c.get("layer_range") for c in configs]
    _join(
        out,
        source,
        [(s, c, c["layers"]) for s, c in zip(shards, configs, strict=True)],
        skipped=[n for c in configs for n in c["skipped"]],
        layer_range="+".join(map(str, ranges)),
        shards=ranges,
        seconds=max(c["seconds"] for c in configs),
    )
    print(f"[merge] {len(names)} layers from {len(shards)} shards -> {out}")


@app.command("mix")
def mix_cmd(
    out: str = typer.Argument(..., help="The new checkpoint."),
    base: str = typer.Argument(..., help="A `cptc` checkpoint."),
    other: str | None = typer.Option(
        None, "--other", help="A `cptc` checkpoint of the same source and recipe at another K."
    ),
    take: str = typer.Option(
        "", "--take", help="Comma-separated layer-name substrings to take from --other."
    ),
    skip: str = typer.Option(
        "", "--skip", help="Comma-separated layer-name substrings to leave in bf16."
    ),
    source: str | None = typer.Option(
        None,
        "--source",
        help="Where the source checkpoint is now, if it has moved; its content is checked.",
    ),
) -> None:
    """A mixed-K or partly bf16 checkpoint from finished ones, without encoding again. A layer's
    codes depend on its own weight, Hessians, table and signs only, so this is what `cptc` writes
    with `--bits-of` and `--skip`."""
    if (other is None) != (not take):
        raise typer.BadParameter("--other and --take go together")
    paths = [base] if other is None else [base, other]
    configs = _same_run(paths)
    where = source or configs[0]["source"]
    admit_output(out, where, *paths)
    every = configs[0]["layers"]
    skips, takes = _matcher("--skip", skip, every), _matcher("--take", take, every)
    skipped = [n for n in every if any(s in n for s in skips)]
    taken = [n for n in every if n not in skipped and any(t in n for t in takes)]
    kept = [n for n in every if n not in skipped and n not in taken]
    if taken and (lacking := set(taken) - set(configs[1]["layers"])):
        raise typer.BadParameter(f"{other} does not hold {sorted(lacking)[:5]}")
    parts = [(p, c, t) for p, c, t in zip(paths, configs, (kept, taken), strict=False) if t]
    _join(
        out,
        where,
        parts,
        skipped=[*configs[0]["skipped"], *skipped],
        mixed_from=[os.path.abspath(p) for p in paths],
    )
    counts = Counter(c["code_of"][n] for _, c, t in parts for n in t)
    print(f"[mix] layers by K {dict(counts)}, {len(skipped)} left in bf16 -> {out}")


# ---------------------------------------------------------------- GPTQ and FP8


@app.command("gptq")
def gptq_cmd(
    checkpoint: str = typer.Argument(...),
    out: str = typer.Argument(...),
    hessians: str = typer.Option(..., "--hessians"),
    bits: int = typer.Option(4, "--bits", help="4: the stored form packs two codes per byte."),
    group: int = typer.Option(128, "--group", help="Input columns per scale; divides 128."),
    device: str = typer.Option("cuda", "--device"),
) -> None:
    """GPTQ, asymmetric integer groups along the input, with X^T X from `hessians`."""
    t0 = time.time()
    admit_output(out, checkpoint)
    if bits != 4:
        raise typer.BadParameter(f"--bits is 4, not {bits}: the stored form packs 4-bit codes")
    if group < 1 or 128 % group:
        raise typer.BadParameter(f"--group divides 128, the rounding block; {group} does not")
    digest = source_digest(checkpoint)
    model = load(checkpoint, device)
    layers = used_linears(model.torso)
    _admit_layers(layers)
    shapes = _shapes(layers)
    if odd := [n for n, (_, cols) in shapes.items() if cols % group or cols % 2]:
        raise typer.BadParameter(f"columns do not split into groups of {group}: {odd[:5]}")
    hs = Hessians(hessians, digest)
    hs.admit(layers)
    tensors: dict[str, torch.Tensor] = {}
    report = {}
    for name, lin in layers.items():
        w = lin.weight.detach().to(device).float()
        h = hs.get_tensor(f"{name}.xtx").to(device)
        q, scales, zeros, hat = rounding.gptq(w, h, bits=bits, group=group)
        report[name] = {"rel_mse": float((hat - w).square().sum() / w.square().sum())}
        tensors[f"{name}.packed"] = pack_nibbles(q)
        tensors[f"{name}.scales"] = scales.to(torch.bfloat16)
        tensors[f"{name}.zeros"] = zeros.to(torch.bfloat16)
    config = {
        "format": "int",
        "bits": bits,
        "group": group,
        "layers": list(layers),
        "rounding": "gptq",
        "hessians": hessians,
        "hessians_run": hs.run,
        "source": os.path.abspath(checkpoint),
        "source_digest": digest,
        "seconds": round(time.time() - t0),
        "layer_error": report,
    }
    publish(checkpoint, out, config, tensors, shapes)
    print(json.dumps({k: v for k, v in config.items() if k not in ("layers", "layer_error")}))


@app.command("fp8")
def fp8_cmd(
    checkpoint: str = typer.Argument(...),
    out: str = typer.Argument(...),
    device: str = typer.Option("cpu", "--device"),
) -> None:
    """FP8 (torchao Float8WeightOnlyConfig, per-row scales), applied at load: no stored form."""
    admit_output(out, checkpoint)
    digest = source_digest(checkpoint)
    layers = used_linears(load(checkpoint, device).torso)
    _admit_layers(layers)
    config = {
        "format": "fp8",
        "layers": list(layers),
        "source": os.path.abspath(checkpoint),
        "source_digest": digest,
    }
    publish(checkpoint, out, config, {}, _shapes(layers))


if __name__ == "__main__":
    app()
