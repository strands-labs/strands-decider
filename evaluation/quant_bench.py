"""Memory against quality for one decision checkpoint, quantized or not (training.quantize).

    python -m evaluation.quant_bench run <checkpoint> --out <dir> [--quant-mode per-forward]
    python -m evaluation.quant_bench compare <baseline-out> <variant-out> ...
    python -m evaluation.quant_bench sensitivity <checkpoint> <variant> --out <file.json>

Data: Typed Decisions (LocalLLaMA/typed-decisions at REVISION, Apache-2.0), the benchmark the
v2 model cards report. Its train split (1,200 cases, 6,000 decisions) is the calibration set
and its test split (400 cases, 2,000 decisions) the evaluation set: disjoint by construction.
Each case is one state and five questions; each question is one row here, labelled with the
argmax of the gold distribution and trained-on as that distribution (`Example.target`).

`run` loads the checkpoint once onto `--device` and reports, on the evaluation split:

- memory: the torso's resident weight bytes, CUDA memory allocated after load and the peak while
  evaluating (through `StrandsDeciderModel`), the same two for the serving engine, and the bytes
  of the quantized layers on disk;
- accuracy, calibration error (`training.evaluate`'s ECE, 10 bins, on the confidence the
  server reports) and NLL, "pre" at the temperature the checkpoint ships with and "post" at a
  temperature fitted by NLL on the calibration split for this checkpoint, as
  `training.evaluate calibrate` fits a v2 checkpoint;
- the benchmark's own scores (accuracy against the gold argmax, KL from gold, Brier, ECE of
  the top probability), pre and post;
- latency: the median and p95 of 30 single-case requests (one state, its five questions)
  through `load_decision_engine`, the engine `strands-decider serve` builds for a model
  checkpoint, after 3 warm-ups.

It writes `result.json` and `predictions.jsonl` (each decision's probabilities, pre and post).
A checkpoint loads at the temperature in its decision_config.json, so the "post" scores are those
of the loaded checkpoint only after `--write-temperature`, which writes the fitted temperature
there and reads it back (refused before any work when that file is a link, as in a Hub cache
snapshot). `temperature.installed` in the result is what the checkpoint loads at after the run.
`compare` reports, for each variant, KL(baseline || variant) per decision and a cluster
bootstrap over cases of the accuracy and ECE differences from the baseline.
`sensitivity` ranks the decoder blocks by how far a variant's version of each one alone moves the
answers, on calibration cases only, to choose the blocks a mixed variant should spare.

Needs pyarrow (the `train` extra installs it with datasets). Results: evaluation/quantization.md.
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import statistics
import time
from typing import Any

import torch
import typer

from strands_decider import core, quant
from strands_decider.modeling import StrandsDeciderModel
from training.data.format import Example
from training.data.strands_v2 import convert
from training.evaluate import (
    Prediction,
    collect_logits,
    fit_temperature,
    predictions_from_logits,
    summarise,
)
from training.quantize import admit_source

app = typer.Typer(help=__doc__.splitlines()[0], no_args_is_help=True)
DATASET = "LocalLLaMA/typed-decisions"
REVISION = "e65960574d6012a7d4bdb87bf624ad4c9f9ae5f1"
BINS = 10


def typed_decisions_cases(split: str) -> list[dict[str, Any]]:
    """The split's cases as {id, workflow, state, questions, gold}, the JSON fields decoded."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    f = hf_hub_download(
        DATASET,
        f"all/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        revision=REVISION,
    )
    cases = []
    for raw in pq.read_table(f).to_pylist():
        cases.append(
            {
                "id": raw["id"],
                "workflow": raw["workflow"],
                "state": json.loads(raw["state"]),
                "questions": json.loads(raw["questions"]),
                "gold": json.loads(raw["gold"]),
            }
        )
    return cases


def to_examples(cases: list[dict[str, Any]]) -> list[Example]:
    """One Example per question, `task` "<case id>/<question name>", in case order."""
    out = []
    for case in cases:
        for name, q in case["questions"].items():
            probs = case["gold"][name]["probabilities"]
            if q["type"] == "noul":
                target: Any = float(probs["true"])
                label: Any = target > 0.5
            elif q["type"] == "choice":
                dist = [float(probs[k]) for k in q["criteria"]]
                target, label = dist, list(q["criteria"])[dist.index(max(dist))]
            else:
                target = [float(probs[str(i)]) for i in range(len(q["criteria"]))]
                label = target.index(max(target))
            ex = convert({"state": case["state"], "question": q, "target": target, "label": label})
            ex.task = f"{case['id']}/{name}"
            out.append(ex)
    return out


def _gold(ex: Example) -> list[float]:
    return ex.target or [float(i == ex.label) for i in range(ex.n_options)]


def top_ece(rows: list[tuple[float, bool]]) -> float:
    """ECE of the top probability over BINS equal bins: the benchmark scorer's ECE."""
    hits, total, conf = [0] * BINS, [0] * BINS, [0.0] * BINS
    for c, ok in rows:
        b = min(int(c * BINS), BINS - 1)
        total[b] += 1
        hits[b] += int(ok)
        conf[b] += c
    n = len(rows)
    return sum(total[b] / n * abs(hits[b] - conf[b]) / total[b] for b in range(BINS) if total[b])


def benchmark_scores(preds: list[Prediction], examples: list[Example]) -> dict[str, float]:
    """Accuracy against the gold argmax, KL from gold, Brier, and the top probability's ECE."""
    rows, kls, briers = [], [], []
    for p, ex in zip(preds, examples, strict=True):
        g, q = _gold(ex), p.probs
        rows.append((max(q), q.index(max(q)) == g.index(max(g))))
        kls.append(kl(g, q))
        briers.append(sum((a - b) ** 2 for a, b in zip(q, g, strict=True)))
    n = len(rows)
    return {
        "accuracy": sum(ok for _, ok in rows) / n,
        "kl_from_gold": sum(kls) / n,
        "brier": sum(briers) / n,
        "ece_top": top_ece(rows),
    }


def kl(p: list[float], q: list[float]) -> float:
    return sum(a * math.log(a / max(b, 1e-12)) for a, b in zip(p, q, strict=True) if a > 0)


def _tensor_bytes(t: torch.Tensor) -> int:
    """Bytes a tensor holds. A torchao weight reports its original dtype: count what is inside."""
    flatten = getattr(t, "__tensor_flatten__", None)
    if flatten is None:
        return t.numel() * t.element_size()
    return sum(_tensor_bytes(getattr(t, name)) for name in flatten()[0])


def _weight_bytes(module: torch.nn.Module) -> int:
    return sum(_tensor_bytes(t) for t in [*module.parameters(), *module.buffers()])


def reuse_decoded(model: torch.nn.Module) -> None:
    """Decode each per-forward layer once and hand every later forward that same tensor. The
    outputs are bit-identical to decoding again; only the time and the memory change."""
    for m in model.modules():
        if isinstance(m, quant.runtime.CPTCLinear) and m.words is not None:
            w = m._rotated(m.words, m.s_in.dtype)
            m._rotated = lambda *_, w=w: w  # type: ignore[method-assign]
        elif isinstance(m, quant.runtime.IntGroupLinear) and m.packed is not None:
            w = m._weight(m.packed).to(m.scales.dtype)
            m._weight = lambda _, w=w: w  # type: ignore[method-assign]


# These CUDA calls name `device`: without it torch uses the current GPU, not `--device`'s.
def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def _reset_peak(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _allocated(device: str) -> int | None:
    return torch.cuda.memory_allocated(device) if device.startswith("cuda") else None


def _peak(device: str) -> int | None:
    return torch.cuda.max_memory_allocated(device) if device.startswith("cuda") else None


def latency(
    checkpoint: str,
    cases: list[dict[str, Any]],
    device: str,
    quant_mode: str,
    n: int = 30,
    host_embeddings: bool = False,
) -> dict[str, Any]:
    """Seconds per single-case request through the serving path (`load_decision_engine`, the
    engine `strands-decider serve` builds for a model checkpoint), after 3 warm-ups; and the
    CUDA memory that engine holds after load."""
    from strands_decider.core import Request
    from strands_decider.decision import load_decision_engine

    gc.collect()  # torchao weights sit in reference cycles: free the evaluated model for real
    _reset_peak(device)
    engine = load_decision_engine(
        checkpoint, device=device, quant_mode=quant_mode, host_embeddings=host_embeddings
    )
    resident = _allocated(device)
    times = []
    for i in range(n + 3):
        case = cases[i % len(cases)]
        request = Request.model_validate({"state": case["state"], "questions": case["questions"]})
        _sync(device)
        t0 = time.perf_counter()
        engine.evaluate(request)
        _sync(device)
        if i >= 3:
            times.append(time.perf_counter() - t0)
    times.sort()
    peak = _peak(device)
    return {
        "p50_s": statistics.median(times),
        "p95_s": times[max(math.ceil(0.95 * len(times)) - 1, 0)],
        "serving_allocated_bytes": resident,
        "serving_peak_bytes": peak,
    }


def admit_temperature(checkpoint: str) -> str:
    """The decision_config.json of `checkpoint`, refused if it is not the checkpoint's own file."""
    path = os.path.join(checkpoint, core.config.FILENAME)
    if os.path.islink(path) or not os.path.isfile(path):
        raise typer.BadParameter(
            f"--write-temperature needs a file {path}, not a link: calibrate a copy "
            "(training.quantize makes one)"
        )
    return path


def write_temperature(checkpoint: str, t: float) -> float:
    """Install `t` in `checkpoint`; returns the temperature that its loaders now read."""
    path = admit_temperature(checkpoint)
    with open(path, encoding="utf-8") as fh:
        settings = json.load(fh)
    settings["temperature"] = t
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        fh.write(json.dumps(settings, indent=2) + "\n")
    os.replace(path + ".tmp", path)
    installed = core.config.DecisionConfig.load(checkpoint).temperature
    if installed != t:
        raise RuntimeError(f"{path} loads temperature {installed}, not the {t} written")
    return installed


@app.command("run")
def run_cmd(
    checkpoint: str = typer.Argument(..., help="A v2 model checkpoint directory."),
    out: str = typer.Option(..., "--out"),
    quant_mode: str = typer.Option("per-forward", "--quant-mode", help=" | ".join(quant.MODES)),
    batch_size: int = typer.Option(16, "--batch-size"),
    limit: int = typer.Option(
        0, "--limit", min=0, help="Cases per split (0: all), for a smoke run."
    ),
    write: bool = typer.Option(
        False,
        "--write-temperature",
        help="Install the fitted temperature in the checkpoint, which then loads as scored.",
    ),
    device: str = typer.Option(
        "cuda",
        "--device",
        help="cuda or cuda:<i>, the GPU loaded and measured; cpu for a smoke run.",
    ),
    latency_n: int = typer.Option(30, "--latency-n"),
    reuse: bool = typer.Option(
        False,
        "--reuse-decoded",
        help="Score quality with weights decoded once: same outputs, faster. Memory after load, "
        "serving memory and latency still use the real path; the evaluation peak is left out.",
    ),
    host_embeddings: bool = typer.Option(
        False,
        "--host-embeddings",
        help="Keep the per-layer embedding table in host memory (E2B and E4B).",
    ),
) -> None:
    """Load, fit the temperature on the train split, evaluate on the test split."""
    held, real = os.path.realpath(checkpoint), os.path.realpath(out)
    if os.path.isdir(held) and os.path.commonpath([held, real]) == held:
        raise typer.BadParameter(f"{out} is in the checkpoint: write to another directory")
    if os.path.exists(os.path.join(out, "result.json")):
        raise typer.BadParameter(f"{out} holds another run's result: write to a new directory")
    if write:
        admit_temperature(checkpoint)
    os.makedirs(out, exist_ok=True)
    calib_cases, test_cases = typed_decisions_cases("train"), typed_decisions_cases("test")
    if limit:
        calib_cases, test_cases = calib_cases[:limit], test_cases[:limit]
    calib, test = to_examples(calib_cases), to_examples(test_cases)

    t0 = time.perf_counter()
    model = StrandsDeciderModel.load(
        checkpoint, quant_mode=quant_mode, bf16_readout=True, host_embeddings=host_embeddings
    )
    model = model.to(device).eval()
    readout_dtype = str(next(model.head.parameters()).dtype)
    _sync(device)
    load_s = time.perf_counter() - t0
    after_load = _allocated(device)
    weights = _weight_bytes(model.torso)
    length = model.config.max_length
    if reuse:
        with torch.no_grad():
            reuse_decoded(model)

    _reset_peak(device)
    t1 = time.perf_counter()
    tl, ty, ts, tex = collect_logits(
        model, test, device=device, batch_size=batch_size, max_length=length
    )
    eval_s = time.perf_counter() - t1
    peak = None if reuse else _peak(device)
    cl, cy, cs, _ = collect_logits(
        model, calib, device=device, batch_size=batch_size, max_length=length
    )
    shipped = float(model.config.temperature)
    fitted = float(fit_temperature(cl, cy, cs))
    eps = model.config.ordinal_smoothing
    pre = predictions_from_logits(tl, ty, ts, tex, shipped, eps)
    post = predictions_from_logits(tl, ty, ts, tex, fitted, eps)
    del model
    lat = latency(checkpoint, test_cases, device, quant_mode, latency_n, host_embeddings)
    installed = write_temperature(checkpoint, fitted) if write else shipped

    q = quant.runtime.read_config(checkpoint) if quant.is_quantized(checkpoint) else None
    skip = ("layers", "layer_error", "codes", "code_of")
    result = {
        "checkpoint": checkpoint,
        "variant": None if q is None else {k: v for k, v in q.items() if k not in skip},
        "quantized_layers": 0 if q is None else len(q["layers"]),
        "quant_mode": None if q is None else ("torchao" if q["format"] == "fp8" else quant_mode),
        "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda") else device,
        "readout_dtype": readout_dtype,
        "reuse_decoded": reuse,
        "host_embeddings": host_embeddings,
        "dataset_revision": REVISION,
        "torch": torch.__version__,
        "memory": {
            "torso_weight_bytes": weights,
            "allocated_after_load_bytes": after_load,
            "peak_allocated_eval_bytes": peak,
            "serving_allocated_bytes": lat.pop("serving_allocated_bytes"),
            "serving_peak_bytes": lat.pop("serving_peak_bytes"),
            "quant_disk_bytes": quant.runtime.stored_bytes(checkpoint),
        },
        "temperature": {"shipped": shipped, "fitted": fitted, "installed": installed},
        "pre": summarise(pre, by_task=False)["overall"],
        "post": summarise(post, by_task=False)["overall"],
        "post_by_kind": summarise(post, by_task=False)["by_kind"],
        "benchmark_pre": benchmark_scores(pre, tex),
        "benchmark_post": benchmark_scores(post, tex),
        "latency": {**lat, "eval_rows_per_s": len(tex) / eval_s, "load_s": load_s},
        "rows": {"calib": len(cl), "test": len(tex)},
    }
    with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    with open(os.path.join(out, "predictions.jsonl"), "w", encoding="utf-8") as fh:
        for a, b, ex in zip(pre, post, tex, strict=True):
            row = {
                "id": ex.task, "kind": ex.kind, "label": a.label, "gold": _gold(ex),
                "pre": a.probs, "post": b.probs,
                "pre_conf": a.confidence, "post_conf": b.confidence,
            }  # fmt: skip
            fh.write(json.dumps(row) + "\n")
    keys = ("memory", "temperature", "pre", "post", "benchmark_post", "latency")
    print(json.dumps({k: result[k] for k in keys}, indent=2))
    if installed != fitted:
        typer.echo(
            f"[run] {checkpoint} loads at temperature {installed}: the post scores are at "
            f"{fitted}, which --write-temperature installs",
            err=True,
        )


def _read(path: str) -> dict[str, dict[str, Any]]:
    with open(os.path.join(path, "predictions.jsonl"), encoding="utf-8") as fh:
        return {r["id"]: r for r in map(json.loads, fh)}


def _stats(ids: list[str], preds: dict[str, dict[str, Any]], key: str) -> tuple[float, float]:
    """Accuracy and the server-confidence ECE of rows `ids` at `key` ("pre" or "post")."""
    rows = []
    for i in ids:
        p = preds[i][key]
        rows.append((preds[i][f"{key}_conf"], p.index(max(p)) == preds[i]["label"]))
    hits, total, conf = [0] * BINS, [0] * BINS, [0.0] * BINS
    for c, ok in rows:
        b = min(int(c * BINS), BINS - 1)
        total[b] += 1
        hits[b] += int(ok)
        conf[b] += c
    n = len(rows)
    ece = sum(total[b] / n * abs(hits[b] - conf[b]) / total[b] for b in range(BINS) if total[b])
    return sum(ok for _, ok in rows) / n, ece


def bootstrap(
    base: dict[str, dict[str, Any]],
    var: dict[str, dict[str, Any]],
    key: str,
    reps: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Cluster bootstrap over cases (a case's five questions share a state) of variant minus
    baseline accuracy and ECE; also the baseline's own ECE standard error."""
    cases: dict[str, list[str]] = {}
    for i in base:
        cases.setdefault(i.split("/")[0], []).append(i)
    names = list(cases)
    rng = random.Random(seed)
    d_acc, d_ece, b_ece = [], [], []
    for _ in range(reps):
        ids = [i for c in (rng.choice(names) for _ in names) for i in cases[c]]
        a0, e0 = _stats(ids, base, key)
        a1, e1 = _stats(ids, var, key)
        d_acc.append(a1 - a0)
        d_ece.append(e1 - e0)
        b_ece.append(e0)
    d_acc.sort()
    d_ece.sort()
    lo, hi = int(0.025 * reps), int(0.975 * reps) - 1
    a0, e0 = _stats(list(base), base, key)
    a1, e1 = _stats(list(base), var, key)
    return {
        "d_accuracy": a1 - a0,
        "d_ece": e1 - e0,
        "d_accuracy_ci95": [d_acc[lo], d_acc[hi]],
        "d_ece_ci95": [d_ece[lo], d_ece[hi]],
        "baseline_ece_se": statistics.pstdev(b_ece),
        "d_accuracy_se": statistics.pstdev(d_acc),
    }


@app.command("compare")
def compare_cmd(
    baseline: str = typer.Argument(..., help="The baseline's `run --out` directory."),
    variants: list[str] = typer.Argument(..., help="Variants' `run --out` directories."),
) -> None:
    """KL to the baseline and bootstrap intervals of each variant's differences, JSON lines."""
    base = _read(baseline)
    for v in variants:
        preds = _read(v)
        if set(preds) != set(base):
            raise SystemExit(f"{v}: not the baseline's decisions")
        row = {"variant": v}
        for key in ("pre", "post"):
            row[f"kl_to_baseline_{key}"] = statistics.mean(
                kl(base[i][key], preds[i][key]) for i in base
            )
            row[key] = bootstrap(base, preds, key)
        print(json.dumps(row))


@app.command("sensitivity")
def sensitivity_cmd(
    checkpoint: str = typer.Argument(..., help="The unquantized v2 model checkpoint."),
    variant: str = typer.Argument(..., help="A `cptc` or `gptq` checkpoint made from it."),
    out: str = typer.Option(..., "--out", help="A JSON file."),
    cases: int = typer.Option(100, "--cases", help="Calibration cases, drawn with a fixed seed."),
    batch_size: int = typer.Option(16, "--batch-size"),
    device: str = typer.Option("cuda", "--device"),
) -> None:
    """Rank the decoder blocks: the KL from the bf16 answers of the bf16 model with one block's
    layers taken from `variant`. Reads calibration cases only, so a mix chosen from it has not
    seen the evaluation split."""
    from safetensors.torch import load_file

    config = quant.runtime.read_config(variant)
    admit_source(checkpoint, config, variant)
    drawn = random.Random(0).sample(typed_decisions_cases("train"), cases)
    rows = to_examples(drawn)
    model = StrandsDeciderModel.load(checkpoint, bf16_readout=True).to(device).eval()
    weights = load_file(os.path.join(variant, quant.QUANT_DIR, quant.runtime.WEIGHTS_FILE))
    linears = quant.runtime.decoder_linears(model.torso)
    shapes = {n: tuple(lin.weight.shape) for n, lin in linears.items()}
    quant.runtime.check(config, weights, shapes, variant)
    t, eps = float(model.config.temperature), model.config.ordinal_smoothing

    def answers() -> list[list[float]]:
        lo, y, s, ex = collect_logits(
            model, rows, device=device, batch_size=batch_size, max_length=model.config.max_length
        )
        return [p.probs for p in predictions_from_logits(lo, y, s, ex, t, eps)]

    base = answers()
    blocks: dict[str, list[str]] = {}
    for name in config["layers"]:
        blocks.setdefault(name.split(".")[1], []).append(name)
    moved = {}
    for block, names in blocks.items():
        kept = {n: linears[n].weight.data for n in names}
        for n in names:
            layer = quant.runtime.stored_layer(config, weights, n, mode="dequantized")
            assert layer.weight is not None
            linears[n].weight.data = layer.weight.data.to(device)
        moved[block] = statistics.mean(kl(a, b) for a, b in zip(base, answers(), strict=True))
        for n, w in kept.items():
            linears[n].weight.data = w
        print(f"[sensitivity] block {block}: {moved[block]:.6f}", flush=True)
    ranked = sorted(moved, key=lambda b: -moved[b])
    with open(out, "w", encoding="utf-8") as fh:
        result = {"variant": variant, "cases": cases, "kl_by_block": moved, "ranked": ranked}
        json.dump(result, fh, indent=2)
    print(json.dumps(ranked))


if __name__ == "__main__":
    app()
