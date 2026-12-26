"""Quantize the decoder's linear layers of a decision checkpoint (training.export_v2, a released v2
model) and write a quantized copy of it.

    python -m training.quantize hessians <checkpoint> --data <rows.jsonl> --out <dir> [--n 2048]
    python -m training.quantize tables <codes.json> --bits 4,3 --depth 16
    python -m training.quantize cptc <checkpoint> <out> --bits 4 --depth 16 [--hessians <dir>]
        [--tables <codes.json>] [--layers a:b]
    python -m training.quantize merge <out> <shard> ...
    python -m training.quantize gptq <checkpoint> <out> --hessians <dir> [--bits 4 --group 128]
    python -m training.quantize fp8 <checkpoint> <out>

The output is the checkpoint's own files (linked, not copied) plus `quant/`
(strands_decider/quant/runtime.py), which `StrandsDeciderModel.load` and the serving backend read. Only nn.Linear layers
inside the decoder blocks are quantized: the readout, the norms and the embeddings keep their
bf16 weights. Layers the model never runs (k_proj and v_proj of the KV-shared layers) are left
out.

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

import functools
import json
import os
import time
import zlib
from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn
import torch.utils.checkpoint
import typer
from safetensors.torch import save_file

from strands_decider.modeling import StrandsDeciderModel
from strands_decider.quant import cptc, hadamard, rounding
from strands_decider.quant.runtime import (
    CONFIG_FILE,
    QUANT_DIR,
    WEIGHTS_FILE,
    decoder_linears,
    pack_nibbles,
)

from .data.collate import CollatorConfig, SystemOneCollator
from .data.format import Example, read_jsonl

app = typer.Typer(help=__doc__.splitlines()[0], no_args_is_help=True)
LOADING = 0.9  # the paper's loading factor (Appendix C.5, scale_override)
CPTC_FORMAT = 1


def used_linears(model: StrandsDeciderModel) -> dict[str, nn.Linear]:
    """The decoder linears the torso built. A KV-shared layer of Gemma 4 builds no k_proj or
    v_proj (transformers 5.27); one that held them but never ran them would be left out too."""
    out = {}
    for name, lin in decoder_linears(model.torso).items():
        parent = model.torso.get_submodule(name.rpartition(".")[0])
        if getattr(parent, "is_kv_shared_layer", False) and name.endswith(("k_proj", "v_proj")):
            continue
        out[name] = lin
    return out


def link_checkpoint(src: str, out: str) -> None:
    """`out` with a link to each of `src`'s files and a copy of decision_config.json (which
    calibration rewrites). An existing quant/ is refused."""
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, QUANT_DIR)):
        raise FileExistsError(f"{out}/{QUANT_DIR} exists")
    for f in os.listdir(src):
        if f == QUANT_DIR or os.path.isdir(os.path.join(src, f)):
            continue
        dst = os.path.join(out, f)
        if os.path.lexists(dst):
            continue
        if f == "decision_config.json":
            with open(os.path.join(src, f), "rb") as a, open(dst, "wb") as b:
                b.write(a.read())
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


def load(checkpoint: str, device: str) -> StrandsDeciderModel:
    from strands_decider.quant.runtime import is_quantized

    if is_quantized(checkpoint):
        raise ValueError("quantization requires the original merged v2 checkpoint")
    # The per-layer embedding table is only looked up here; host memory leaves the GPU to H.
    model = StrandsDeciderModel.load(checkpoint, bf16_readout=True, host_embeddings=True)
    return model.to(device).eval()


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


@app.command("hessians")
def hessians_cmd(
    checkpoint: str = typer.Argument(...),
    data: str = typer.Option(..., "--data", help="Rows (training Examples) to collect over."),
    out: str = typer.Option(..., "--out"),
    n: int = typer.Option(2048, "--n", help="Sequences (one question each)."),
    layers_range: str = typer.Option(
        "", "--layers", help="a:b, the decoder layer indices of this pass."
    ),
    seed: int = typer.Option(0, "--seed"),
    device: str = typer.Option("cuda", "--device"),
) -> None:
    """Collect Sketch-B Hessians (and X^T X for GPTQ) of the used decoder linears, into one
    file per decoder layer. A pass over `--layers a:b` holds only those layers' factors; every
    pass sees the same sequences and the same sampled labels."""
    import random

    # TF32 products: their error is far below the 1% damping that rounding adds to H.
    torch.set_float32_matmul_precision("high")
    model = load(checkpoint, device)
    for p in model.parameters():
        p.requires_grad_(False)
    every = used_linears(model)
    lo, _, hi = layers_range.partition(":")
    first, last = int(lo or 0), int(hi or 10**9)
    layers = {k: v for k, v in every.items() if first <= int(k.split(".")[1]) < last}
    for lin in layers.values():  # the hooks need a graph through every layer's input
        lin.weight.requires_grad_(True)
    examples: list[Example] = list(read_jsonl(data))
    random.Random(seed).shuffle(examples)
    examples = examples[:n]
    coll = SystemOneCollator(
        model.tokenizer,
        CollatorConfig(max_length=model.config.max_length, render="strands-chat"),
        train=False,
    )
    taps = _Taps(layers)
    _recompute(list(model.torso.get_submodule("layers").children())[last:])
    gen = torch.Generator(device=device).manual_seed(seed)
    t0, done = time.time(), 0
    for ex in examples:
        try:
            batch = coll([ex])
        except ValueError:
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
    os.makedirs(out, exist_ok=True)
    by_index: dict[str, list[str]] = {}
    for name in layers:
        by_index.setdefault(name.split(".")[1], []).append(name)
    for idx, names in by_index.items():
        # Scaled in place, then moved off the device: the factors fill it, a second copy may not fit.
        t = {}
        for name in names:
            t[f"{name}.h_in"] = taps.h_in.pop(name).div_(done).cpu()
            t[f"{name}.h_out"] = taps.h_out.pop(name).div_(done).cpu()
            t[f"{name}.xtx"] = taps.xtx.pop(name).div_(max(taps.tokens, 1)).cpu()
        save_file(t, os.path.join(out, f"layer{idx}.safetensors"))
    meta = {
        "checkpoint": checkpoint,
        "data": data,
        "layers": layers_range or "all",
        "sequences": done,
        "tokens": taps.tokens,
        "seed": seed,
        "sketch": "B",
        "loss": "decision readout NLL of a label sampled from the model (true Fisher)",
        "seconds": round(time.time() - t0),
    }
    with open(
        os.path.join(out, f"hessians-{first}-{min(last, 10**4)}.json"), "w", encoding="utf-8"
    ) as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta))


class Hessians:
    """The per-layer files `hessians` wrote, read one tensor at a time."""

    def __init__(self, path: str):
        self.path = path
        self._open: dict[str, Any] = {}

    def get_tensor(self, key: str) -> torch.Tensor:
        from safetensors import safe_open

        idx = key.split(".")[1]
        if idx not in self._open:
            f = os.path.join(self.path, f"layer{idx}.safetensors")
            if not os.path.exists(f):
                raise FileNotFoundError(f"{f}: no Hessians for decoder layer {idx}")
            self._open[idx] = safe_open(f, framework="pt")
        t: torch.Tensor = self._open[idx].get_tensor(key)
        return t


def _hessians(path: str | None) -> Hessians | None:
    return None if path is None else Hessians(path)


# ---------------------------------------------------------------- CPTC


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


def _layer_range(spec: str) -> tuple[int, int]:
    lo, _, hi = spec.partition(":")
    return int(lo or 0), int(hi or 10**9)


@app.command("tables")
def tables_cmd(
    out: str = typer.Argument(..., help="A JSON file for the codes."),
    bits: str = typer.Option("4,3", "--bits", help="Comma-separated K."),
    depth: int = typer.Option(16, "--depth"),
    samples: int = typer.Option(1 << 20, "--samples"),
    rounds: int = typer.Option(12, "--rounds"),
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
    table_samples: int = typer.Option(1 << 20, "--table-samples"),
    table_rounds: int = typer.Option(12, "--table-rounds"),
    tables: str | None = typer.Option(None, "--tables", help="From `tables`; else generated."),
    layers_range: str = typer.Option("", "--layers", help="a:b, the decoder layers of a shard."),
    seed: int = typer.Option(0, "--seed", help="The RHT sign vectors."),
    group_tiles: int = typer.Option(1 << 13, "--group-tiles", help="Tiles per encoder call."),
    group_layers: int = typer.Option(
        1, "--group-layers", help="Decoder layers rounded together: more memory, fewer calls."
    ),
    device: str = typer.Option("cuda", "--device"),
) -> None:
    """CPTC: RHT, one scale per matrix, adaptive rounding, K bits per value. A `--layers` shard
    writes only its layers; `merge` joins shards into one checkpoint."""
    t0 = time.time()
    model = load(checkpoint, device)
    first, last = _layer_range(layers_range)
    layers = {n: m for n, m in used_linears(model).items() if first <= int(n.split(".")[1]) < last}
    skipped = [n for n in layers if any(s and s in n for s in skip.split(","))]
    names = [n for n in layers if n not in skipped]
    overrides = dict(kv.split("=") for kv in bits_of.split(",") if kv)
    k_of = {n: next((int(k) for s, k in overrides.items() if s in n), bits) for n in names}
    codes: dict[int, cptc.Code] = {}
    table_bits: dict[int, float] = {}
    stored = {}
    if tables:
        with open(tables, encoding="utf-8") as fh:
            stored = json.load(fh)
    for k in sorted(set(k_of.values())):
        if str(k) in stored:
            codes[k] = cptc.Code.from_dict(stored[str(k)]["code"])
            table_bits[k] = float(stored[str(k)]["effective_bits"])
            if codes[k].depth != depth:
                raise typer.BadParameter(f"{tables}: K={k} is L={codes[k].depth}, not {depth}")
        else:
            codes[k], table_bits[k] = make_code(
                k, depth, samples=table_samples, rounds=table_rounds, device=device
            )
        print(f"[cptc] table L={depth} K={k}: {table_bits[k]:.3f} effective bits", flush=True)
    hs = _hessians(hessians)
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
            by_layer.setdefault(int(n.split(".")[1]) // group_layers, []).append(n)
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
    link_checkpoint(checkpoint, out)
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
        "loading": LOADING,
        "seed": seed,
        "layer_range": layers_range or "all",
        "source": checkpoint,
        "seconds": round(time.time() - t0),
        "layer_error": report,
    }
    write_quant(out, config, tensors)
    print(
        json.dumps(
            {
                k: v
                for k, v in config.items()
                if k not in ("layers", "layer_error", "codes", "code_of")
            }
        )
    )


# ---------------------------------------------------------------- GPTQ and FP8


@app.command("merge")
def merge_cmd(
    out: str = typer.Argument(..., help="The merged checkpoint."),
    shards: list[str] = typer.Argument(..., help="`cptc --layers` outputs of one checkpoint."),
) -> None:
    """Join CPTC shards (the same source, codes and seed; disjoint layers) into one checkpoint."""
    from safetensors.torch import load_file

    configs = []
    for s in shards:
        with open(os.path.join(s, QUANT_DIR, CONFIG_FILE), encoding="utf-8") as fh:
            configs.append(json.load(fh))
    first = configs[0]
    same = ("format", "source", "seed", "codes", "rounding", "hessians", "loading")
    for s, c in zip(shards, configs, strict=True):
        if any(c.get(k) != first.get(k) for k in same):
            raise typer.BadParameter(f"{s}: not a shard of the same run as {shards[0]}")
    names = [n for c in configs for n in c["layers"]]
    if len(set(names)) != len(names):
        raise typer.BadParameter("shards overlap")
    tensors: dict[str, torch.Tensor] = {}
    for s in shards:
        tensors |= load_file(os.path.join(s, QUANT_DIR, WEIGHTS_FILE))
    link_checkpoint(first["source"], out)
    config = {
        **first,
        "layers": names,
        "skipped": [n for c in configs for n in c["skipped"]],
        "code_of": {k: v for c in configs for k, v in c["code_of"].items()},
        "layer_error": {k: v for c in configs for k, v in c["layer_error"].items()},
        "layer_range": "all",
        "shards": [c.get("layer_range") for c in configs],
        "seconds": max(c["seconds"] for c in configs),
    }
    write_quant(out, config, tensors)
    print(f"[merge] {len(names)} layers from {len(shards)} shards -> {out}")


@app.command("gptq")
def gptq_cmd(
    checkpoint: str = typer.Argument(...),
    out: str = typer.Argument(...),
    hessians: str = typer.Option(..., "--hessians"),
    bits: int = typer.Option(4, "--bits"),
    group: int = typer.Option(128, "--group"),
    device: str = typer.Option("cuda", "--device"),
) -> None:
    """GPTQ, asymmetric integer groups along the input, with X^T X from `hessians`."""
    t0 = time.time()
    model = load(checkpoint, device)
    layers = used_linears(model)
    hs = Hessians(hessians)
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
    link_checkpoint(checkpoint, out)
    config = {
        "format": "int",
        "bits": bits,
        "group": group,
        "layers": list(layers),
        "rounding": "gptq",
        "hessians": hessians,
        "source": checkpoint,
        "seconds": round(time.time() - t0),
        "layer_error": report,
    }
    write_quant(out, config, tensors)
    print(json.dumps({k: v for k, v in config.items() if k not in ("layers", "layer_error")}))


@app.command("fp8")
def fp8_cmd(
    checkpoint: str = typer.Argument(...),
    out: str = typer.Argument(...),
    device: str = typer.Option("cpu", "--device"),
) -> None:
    """FP8 (torchao Float8WeightOnlyConfig, per-row scales), applied at load: no stored form."""
    model = load(checkpoint, device)
    link_checkpoint(checkpoint, out)
    write_quant(
        out, {"format": "fp8", "layers": list(used_linears(model)), "source": checkpoint}, {}
    )


if __name__ == "__main__":
    app()
