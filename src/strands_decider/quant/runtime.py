"""Quantized linear layers, and installing a quantized checkpoint's layers into a loaded torso.

A quantized checkpoint is a model checkpoint directory with a `quant/` folder beside its files:
`quant/quant.json` names the format and the quantized layers (their module names in the torso),
and `quant/weights.safetensors` holds each layer's stored form. `StrandsDeciderModel.load`
reads the checkpoint's bf16 weights, then `apply` replaces those layers.

Formats:

- `cptc`: each weight W [m, n] is stored as W~ = U W V^T (the Random Hadamard Transform, U and V
  from sign vectors), divided by one scale and coded by CPTC in 16 x 16 tiles of 256 values,
  K bits per value. The layer computes y = x W^T as (x V^T) W~^T U, so only W~ is decoded.
- `int`: GPTQ's asymmetric integer groups along the input dimension, two 4-bit codes per byte.
- `fp8`: no stored form; torchao converts the bf16 weights to float8 at load.

Two runtimes (`mode`):

- `dequantized`: decode every weight once at load into a bf16 nn.Linear weight. Same memory and
  speed as bf16 at inference; the saving is on disk only.
- `per-forward`: keep the stored form and decode the weight inside each forward, then drop it.
  The memory saving is realised at inference, at the cost of a decode per layer per forward.
  On CUDA torch.compile fuses CPTC's decode into one kernel, compiled at the first forward.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import os
import re
import shlex
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.config import FILENAME as SETTINGS_FILE
from . import cptc
from .hadamard import hadamard, products

QUANT_DIR = "quant"
CONFIG_FILE = "quant.json"
WEIGHTS_FILE = "weights.safetensors"
MODES = ("per-forward", "dequantized")
CPTC_FORMAT = 1
TILE = 16


def is_quantized(path: str) -> bool:
    """Whether checkpoint directory `path` has a `quant/` folder. One without its quant.json is a
    broken copy, which `read_config` reports, not an unquantized checkpoint. A download that left
    the folder out is not one either: it raises ValueError, and so does one that may have, or one
    whose folder is not from the same revision as its other files."""
    if _has_quant(path):
        return True
    if _left_out(path):
        raise ValueError(
            f"{path} is an incomplete download: its repository has a {QUANT_DIR}/ folder "
            "(training.quantize), and this copy does not. Its original weights would be used with "
            "the temperature fitted for the quantized ones. Download the whole repository, into an "
            "empty directory if this one has held another revision"
        )
    return False


def unread(checkpoint: str, reader: str) -> str:
    """Why `reader`, which loads only a checkpoint's own weights, refuses a quantized one."""
    return (
        f"{checkpoint} has a {QUANT_DIR}/ folder (training.quantize), which {reader} does not read: "
        "it would use the original weights with the temperature fitted for the quantized ones. Use "
        "the checkpoint that this one was made from; `strands-decider serve` reads this one"
    )


def refuse_unread(checkpoint: str, reader: str, revision: str | None = None) -> None:
    """Raise ValueError if `checkpoint`, a directory or a Hub repo at `revision`, is quantized, or
    is a download of a quantized one or of mixed revisions. `reader` loads only a checkpoint's own
    weights. A Hub repo whose files cannot be listed, or a download of one, is refused too."""
    if os.path.isdir(checkpoint):
        quantized = _has_quant(checkpoint) or _left_out(checkpoint)
    else:
        quantized = _names_quant(_repo_files(checkpoint, revision))
    if quantized:
        raise ValueError(unread(checkpoint, reader))


def _names_quant(files: Iterable[str], checkpoint: str = ".") -> bool:
    """Whether a repo with these files has a `quant/` folder in its directory `checkpoint`."""
    folder = (PurePosixPath(checkpoint) / QUANT_DIR).as_posix()
    return any(name.startswith(f"{folder}/") for name in files)


_COMMIT = re.compile("[0-9a-f]{40}")
# A repo's directory in the Hub cache, at one commit.
_SNAPSHOT = re.compile(r"(?P<cache>.+)/models--(?P<repo>[^/]+)/snapshots/(?P<commit>[0-9a-f]{40})")


def _left_out(path: str) -> bool:
    """Whether directory `path`, which has no `quant/` folder, was downloaded from a Hub revision
    that has one there. A download holds the files that were asked for, not all that the repo has.
    Raises ValueError if `path` is a download whose revision's files cannot be listed.

    Two directories are known to be downloads: a snapshot in the Hub cache, by its name, and a
    `--local-dir` download, by the record that it keeps of each file. `path` may be a folder inside
    one. Any other directory is not a download."""
    real = Path(os.path.realpath(path))
    for root in (real, *real.parents):
        inside = real.relative_to(root).as_posix()
        if snapshot := _SNAPSHOT.fullmatch(str(root)):
            repo = snapshot["repo"].replace("--", "/")
            files = _repo_files(repo, snapshot["commit"], snapshot["cache"])
            return _names_quant(files, inside)
        if records := list((root / _RECORDS / inside).glob("*.metadata")):
            return _names_quant(_local_dir_files(root, records), inside)
    return False


_RECORDS = Path(".cache", "huggingface", "download")


def _has_quant(path: str) -> bool:
    """Whether directory `path` has a `quant/` folder. Raises ValueError if the folder and the
    checkpoint's other files are known to be from different places."""
    if not os.path.isdir(os.path.join(path, QUANT_DIR)):
        return False
    _refuse_mixed(path)
    return True


def _refuse_mixed(path: str) -> None:
    """Raise ValueError if `path`, which has a `quant/` folder, is a `--local-dir` download whose
    quantized layers, weights and settings are not all of one revision. `hf download` into a
    directory that holds another revision keeps the files that the new one does not have.

    A temperature refitted in place leaves the records as they are. Layers quantized in place have
    none, and are admitted once the downloaded temperature has been replaced."""
    real = Path(os.path.realpath(path))
    layers = [f"{QUANT_DIR}/{name}" for name in (CONFIG_FILE, WEIGHTS_FILE)]
    others = [SETTINGS_FILE, "config.json", *sorted(f.name for f in real.glob("*.safetensors"))]
    for root in (real, *real.parents):
        records = root / _RECORDS / real.relative_to(root)
        commits = {
            name: _record(records / f"{name}.metadata")[0]
            for name in (*layers, *others)
            if (real / name).is_file()
        }
        if any(commit is not None for commit in commits.values()):
            break
    else:
        return
    of_layers = {commits[name] for name in layers if name in commits}
    of_others = {commits[name] for name in others if name in commits}
    if len(of_others) == 1 and _COMMIT.fullmatch(next(iter(of_others)) or ""):
        if of_layers <= of_others:
            return
        settings = real / SETTINGS_FILE
        if of_layers == {None} and settings.is_file():
            etag = _record(records / f"{SETTINGS_FILE}.metadata")[1]
            if etag not in _etags(settings.read_bytes()):
                return
    selected = commits.get(SETTINGS_FILE) or ""
    command = ["hf", "download", "REPO"]
    command += ["--revision", selected] if _COMMIT.fullmatch(selected) else []
    sources = "; ".join(
        f"{name}: {'not downloaded' if commit is None else commit or 'unreadable record'}"
        for name, commit in commits.items()
    )
    raise ValueError(
        f"{path} mixes the files of different revisions, so its {QUANT_DIR}/ folder may not belong "
        "with its weights and its temperature: `hf download` keeps the files that a directory "
        "already has and the new revision does not. Download into an empty directory instead: "
        f"`{shlex.join(command)} --local-dir EMPTY_DIR`, with the repository's name for REPO and "
        f"the revision that you want. The commit of each file here: {sources}"
    )


def _record(path: Path) -> tuple[str | None, str]:
    """The commit and the etag in a download's record of one file; (None, "") without a record."""
    if not path.is_file():
        return None, ""
    commit, etag, *_ = [*path.read_text("utf-8").split("\n"), "", ""]
    return commit.strip(), etag.strip()


def _etags(content: bytes) -> tuple[str, str]:
    """The Hub's etags for a file with this content: its git blob's id, or in LFS its SHA-256."""
    blob = hashlib.sha1(b"blob %d\0" % len(content) + content, usedforsecurity=False)
    return blob.hexdigest(), hashlib.sha256(content).hexdigest()


def _local_dir_files(root: Path, records: list[Path]) -> list[str]:
    """The files of each revision that `records`, of files in the `--local-dir` download `root`,
    name. Only a download of the whole repo, or of a pattern, keeps the list of them."""
    from huggingface_hub import get_cached_repo_tree
    from huggingface_hub.errors import CachedRepoTreeNotFoundError

    # Oldest first: the commands for two unlisted revisions then end with the newest one's files.
    records = sorted(records, key=lambda record: record.stat().st_mtime)
    files = []
    for commit in dict.fromkeys(_record(r)[0] or "" for r in records):
        known = _COMMIT.fullmatch(commit)
        try:
            if not known:
                raise CachedRepoTreeNotFoundError(f"{commit!r} is not a commit")
            # with a commit and a local_dir, the repo's name is not used
            tree = get_cached_repo_tree("local/dir", revision=commit, local_dir=root)
        except CachedRepoTreeNotFoundError as e:
            command = ["hf", "download", "REPO", *(["--revision", commit] if known else [])]
            command += ["--local-dir", str(root)]
            raise ValueError(
                f"{root}: cannot tell whether the repository that it was downloaded from has a "
                f"{QUANT_DIR}/ folder, because the download kept no list of the repository's "
                "files: one of single files does not, nor one by huggingface_hub 1.21 or earlier. "
                f"With network access, `{shlex.join(command)}`, with that repository's name for "
                "REPO, fetches what is missing and keeps the list"
            ) from e
        files += [file.path for file in tree]
    return files


def _repo_files(repo: str, revision: str | None, cache: str | None = None) -> list[str]:
    """The files of Hub repo `repo` at `revision`: the Hub's list, or the one that a download of
    the repo leaves in the cache. The cache comes first for a commit, whose files are fixed."""
    import huggingface_hub

    # vLLM passes a `str` that reads as the branch and carries the commit it resolved to.
    revision = getattr(revision, "resolved", revision)

    def hub() -> list[str]:
        return list(huggingface_hub.HfApi().list_repo_files(repo, revision=revision))

    def cached() -> list[str]:
        tree = huggingface_hub.get_cached_repo_tree(repo, revision=revision, cache_dir=cache)
        return [file.path for file in tree]

    lookups = {"the Hub": hub, "the cache": cached}
    failed = []
    for where in reversed(lookups) if _COMMIT.fullmatch(revision or "") else lookups:
        try:
            return lookups[where]()
        except Exception as e:  # offline, private, no such repo, never downloaded, ...
            failed.append(f"{where}: {type(e).__name__}: {e}")
    command = ["hf", "download", repo]
    if revision:
        command += ["--revision", revision]
    if cache and cache != os.path.realpath(huggingface_hub.constants.HF_HUB_CACHE):
        command += ["--cache-dir", cache]
    raise ValueError(
        f"{repo}: cannot tell whether it has a {QUANT_DIR}/ folder, because its files could not be "
        f"listed. With network access, `{shlex.join(command)}` keeps the list for offline use. "
        + "; ".join(failed)
    )


def read_config(path: str) -> dict[str, Any]:
    """The quant.json of checkpoint `path`. Raises ValueError as `is_quantized` does if the
    folder is not from the same revision as the checkpoint's other files."""
    _has_quant(path)
    with open(os.path.join(path, QUANT_DIR, CONFIG_FILE), encoding="utf-8") as fh:
        config: dict[str, Any] = json.load(fh)
    return config


def tiles_to_matrix(tiles: torch.Tensor, m: int, n: int) -> torch.Tensor:
    """[m/16, n/16, 256] tile values -> [m, n]."""
    return tiles.view(m // TILE, n // TILE, TILE, TILE).permute(0, 2, 1, 3).reshape(m, n)


def matrix_to_tiles(w: torch.Tensor) -> torch.Tensor:
    m, n = w.shape
    return w.view(m // TILE, TILE, n // TILE, TILE).permute(0, 2, 1, 3).reshape(-1, TILE * TILE)


def _decode(
    words: torch.Tensor,
    table: torch.Tensor,
    a0: int,
    a1: int,
    bits: int,
    m: int,
    n: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """The matrix [m, n] that `words` codes with the values of `table`, in `dtype`."""
    vals = table[cptc.table_index(cptc.windows(words, bits), a0, a1)]
    return tiles_to_matrix(vals, m, n).to(dtype)


@functools.cache
def _fused() -> Callable[..., torch.Tensor]:
    """`_decode` as one GPU kernel, with the same bits. Without Triton, which torch.compile needs
    to make it, `_decode` itself."""
    if importlib.util.find_spec("triton") is None:
        return _decode
    fused: Callable[..., torch.Tensor] = torch.compile(_decode, dynamic=True)
    return fused


class CPTCLinear(nn.Module):
    """y = x W^T for a CPTC-coded W~ = U W V^T / scale, U = H_m diag(s_out), V = H_n diag(s_in)."""

    def __init__(
        self,
        words: torch.Tensor,  # int32 [m/16 * n/16, 256 * K / 32]
        s_in: torch.Tensor,
        s_out: torch.Tensor,
        scale: float,
        code: cptc.Code,
        *,
        mode: str = "per-forward",
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode is one of {', '.join(MODES)}, not {mode!r}")
        self.in_features, self.out_features = s_in.numel(), s_out.numel()
        self.code = code
        self.mode = mode
        self.register_buffer("s_in", s_in.to(dtype))
        self.register_buffer("s_out", s_out.to(dtype))
        self.register_buffer("table", code.table.float() * float(scale))
        self.s_in: torch.Tensor
        self.s_out: torch.Tensor
        self.table: torch.Tensor
        self.words: torch.Tensor | None
        self.weight: nn.Parameter | None
        if mode == "dequantized":
            self.register_buffer("words", None)
            self.weight = nn.Parameter(self._weight(words).to(dtype), requires_grad=False)
        else:
            self.register_buffer("words", words.contiguous())
            self.weight = None

    def _rotated(self, words: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """W~, decoded."""
        c, m, n = self.code, self.out_features, self.in_features
        decode = _fused() if words.is_cuda else _decode
        return decode(words, self.table.to(words.device), c.a0, c.a1, c.bits, m, n, dtype)

    def _weight(self, words: torch.Tensor) -> torch.Tensor:
        """W = U^T W~ V, in float32."""
        w = self._rotated(words)
        w = hadamard(w.T, transpose=True).T * self.s_out.float()[:, None].to(w.device)
        return hadamard(w, transpose=True) * self.s_in.float().to(w.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight is not None:
            return F.linear(x, self.weight)
        assert self.words is not None
        # The two transforms run in float32; only the product runs in the activations' dtype.
        xr = products(x.float() * self.s_in.float()).to(x.dtype)  # x V^T
        y = F.linear(xr, self._rotated(self.words, x.dtype))
        return (products(y.float(), transpose=True) * self.s_out.float()).to(x.dtype)  # y U

    def extra_repr(self) -> str:
        c = self.code
        return f"{self.in_features}, {self.out_features}, K={c.bits}, L={c.depth}, {self.mode}"


class IntGroupLinear(nn.Module):
    """y = x W^T for W = scale * (q - zero), q in [0, 2**bits), per group of input columns."""

    def __init__(
        self,
        packed: torch.Tensor,  # uint8 [m, n/2]: two 4-bit codes per byte, low nibble first
        scales: torch.Tensor,
        zeros: torch.Tensor,
        *,
        bits: int,
        group: int,
        mode: str = "per-forward",
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        if bits != 4:
            raise ValueError("the int format packs 4-bit codes")
        if mode not in MODES:
            raise ValueError(f"mode is one of {', '.join(MODES)}, not {mode!r}")
        self.out_features, self.in_features = packed.shape[0], packed.shape[1] * 2
        self.bits, self.group, self.mode = bits, group, mode
        self.register_buffer("scales", scales.to(dtype))
        self.register_buffer("zeros", zeros.to(dtype))
        self.scales: torch.Tensor
        self.zeros: torch.Tensor
        self.packed: torch.Tensor | None
        self.weight: nn.Parameter | None
        if mode == "dequantized":
            self.register_buffer("packed", None)
            self.weight = nn.Parameter(self._weight(packed).to(dtype), requires_grad=False)
        else:
            self.register_buffer("packed", packed.contiguous())
            self.weight = None

    def _weight(self, packed: torch.Tensor) -> torch.Tensor:
        q = torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape(self.out_features, -1)
        q = q.view(self.out_features, -1, self.group).float()
        s = self.scales.float().to(q.device)[..., None]
        z = self.zeros.float().to(q.device)[..., None]
        return ((q - z) * s).reshape(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight is not None:
            return F.linear(x, self.weight)
        assert self.packed is not None
        return F.linear(x, self._weight(self.packed).to(x.dtype))


def pack_nibbles(codes: torch.Tensor) -> torch.Tensor:
    """uint8 codes [m, n] below 16 -> [m, n/2], the even column in the low nibble."""
    c = codes.to(torch.uint8)
    return c[:, 0::2] | (c[:, 1::2] << 4)


def decoder_linears(torso: nn.Module) -> dict[str, nn.Linear]:
    """Every nn.Linear inside the decoder blocks (`layers.*`), by module name in the torso.
    The readout, the norms and the embeddings are not among them."""
    return {
        name: mod
        for name, mod in torso.named_modules()
        if isinstance(mod, nn.Linear) and name.startswith("layers.")
    }


def _cptc_code(config: dict[str, Any], name: str) -> cptc.Code:
    key = config["code_of"][name]
    code = cptc.Code.from_dict(config["codes"][key])
    if str(code.bits) != key:
        raise ValueError(f"the K={key} code holds a K={code.bits} table")
    return code


def _stored_form(
    config: dict[str, Any], name: str, m: int, n: int
) -> dict[str, tuple[torch.dtype | None, tuple[int, ...]]]:
    """The tensors that hold layer `name` [m, n]: suffix -> (dtype, None for any; shape)."""
    if config["format"] == "cptc":
        if m % TILE or n % TILE:
            raise ValueError(f"a {m} x {n} matrix is not made of {TILE} x {TILE} tiles")
        words = cptc.BLOCK * _cptc_code(config, name).bits // 32
        tiles = (m // TILE) * (n // TILE)
        return {
            "words": (torch.int32, (tiles, words)),
            "s_in": (None, (n,)),
            "s_out": (None, (m,)),
            "scale": (None, ()),
        }
    bits, group = int(config["bits"]), int(config["group"])
    if bits != 4:
        raise ValueError(f"the int format packs 4-bit codes, not {bits}-bit")
    if n % 2 or group < 1 or n % group:
        raise ValueError(f"{n} columns do not split into groups of {group}, two codes per byte")
    groups = (None, (m, n // group))
    return {"packed": (torch.uint8, (m, n // 2)), "scales": groups, "zeros": groups}


def check(
    config: dict[str, Any],
    weights: dict[str, torch.Tensor],
    shapes: Mapping[str, tuple[int, ...]],
    where: str,
) -> None:
    """Raise ValueError unless `config` and `weights` are a stored form that `apply` can install
    into layers of these `shapes`. `training.quantize` runs it before it publishes a checkpoint,
    `apply` before it replaces a layer: what one writes, the other loads."""
    fmt, layers = config["format"], config["layers"]
    if fmt not in ("cptc", "int", "fp8"):
        raise ValueError(f"{where}: unknown quantized format {fmt!r}")
    if not layers:
        raise ValueError(f"{where}: no quantized layers")
    if fmt == "cptc" and config.get("format_version", CPTC_FORMAT) != CPTC_FORMAT:
        raise ValueError(f"{where}: cptc format version {config['format_version']} is not known")
    if fmt == "fp8":
        return
    for name in layers:
        try:
            form = _stored_form(config, name, *shapes[name])
        except KeyError as exc:
            raise ValueError(f"{where}: {name}: {exc} is missing") from exc
        except ValueError as exc:
            raise ValueError(f"{where}: {name}: {exc}") from exc
        for suffix, (dtype, shape) in form.items():
            t = weights.get(f"{name}.{suffix}")
            if t is None:
                raise ValueError(f"{where}: {name}.{suffix} is not stored")
            if tuple(t.shape) != shape or (dtype is not None and t.dtype != dtype):
                want = f"{dtype or 'any dtype'} {list(shape)}"
                raise ValueError(
                    f"{where}: {name}.{suffix} is {t.dtype} {list(t.shape)}, not {want}"
                )


def stored_layer(
    config: dict[str, Any],
    weights: dict[str, torch.Tensor],
    name: str,
    *,
    mode: str = "per-forward",
    dtype: torch.dtype = torch.bfloat16,
) -> CPTCLinear | IntGroupLinear:
    """Layer `name` of a stored form that passed `check`."""
    if config["format"] == "cptc":
        return CPTCLinear(
            weights[f"{name}.words"],
            weights[f"{name}.s_in"],
            weights[f"{name}.s_out"],
            float(weights[f"{name}.scale"]),
            _cptc_code(config, name),
            mode=mode,
            dtype=dtype,
        )
    return IntGroupLinear(
        weights[f"{name}.packed"],
        weights[f"{name}.scales"],
        weights[f"{name}.zeros"],
        bits=int(config["bits"]),
        group=int(config["group"]),
        mode=mode,
        dtype=dtype,
    )


def _set(torso: nn.Module, name: str, module: nn.Module) -> None:
    parent, _, leaf = name.rpartition(".")
    setattr(torso.get_submodule(parent) if parent else torso, leaf, module)


def apply(torso: nn.Module, path: str, *, mode: str = "per-forward") -> dict[str, Any]:
    """Replace the quantized layers of checkpoint `path` in `torso`, in place. Returns the
    checkpoint's quant.json, with the runtime `mode` added."""
    from safetensors.torch import load_file

    if mode not in MODES:
        raise ValueError(f"mode is one of {', '.join(MODES)}, not {mode!r}")
    config = read_config(path)
    layers = config["layers"]
    targets = decoder_linears(torso)
    missing = [n for n in layers if n not in targets]
    if missing:
        raise ValueError(f"{path}: quantized layers the torso doesn't have: {missing[:5]}")
    fmt = config["format"]
    weights = {}
    if fmt != "fp8":
        weights = load_file(os.path.join(path, QUANT_DIR, WEIGHTS_FILE))
    check(config, weights, {n: tuple(targets[n].weight.shape) for n in layers}, path)
    if fmt == "fp8":
        _apply_fp8(torso, layers)
        return {**config, "mode": "torchao"}
    for name in layers:
        lin = targets[name]
        if getattr(lin, "bias", None) is not None:
            raise ValueError(f"{name}: quantized layers have no bias")
        new = stored_layer(config, weights, name, mode=mode, dtype=lin.weight.dtype)
        _set(torso, name, new.to(lin.weight.device))
    return {**config, "mode": mode}


def _apply_fp8(torso: nn.Module, layers: list[str]) -> None:
    """torchao's float8 weight-only conversion of `layers` (per-row scales)."""
    from torchao.quantization import Float8WeightOnlyConfig, quantize_

    names = set(layers)
    lookup = {id(m): n for n, m in torso.named_modules()}
    quantize_(torso, Float8WeightOnlyConfig(), filter_fn=lambda m, fqn: lookup.get(id(m)) in names)


def stored_bytes(path: str) -> int:
    """Bytes of the quantized layers' stored form on disk."""
    f = os.path.join(path, QUANT_DIR, WEIGHTS_FILE)
    return os.path.getsize(f) if os.path.exists(f) else 0
