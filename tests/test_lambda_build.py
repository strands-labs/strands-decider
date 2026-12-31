"""The Lambda image build (deploy/lambda/scripts/build_artifact.py): what it fetches, and the
checkpoints it refuses before converting anything."""

from __future__ import annotations

import hashlib
import importlib
import sys
import types
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "deploy" / "lambda" / "scripts"


@pytest.fixture
def build_artifact(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return importlib.import_module("build_artifact")


def _s3(monkeypatch, objects):
    """boto3 over `objects` (key to bytes), one key per listing page; returns the keys that are
    downloaded."""
    downloaded = []

    class Client:
        def get_paginator(self, name):
            def paginate(Bucket, Prefix):
                listing = [
                    {"Key": k, "Size": len(v)} for k, v in objects.items() if k.startswith(Prefix)
                ]
                return [{"Contents": [obj]} for obj in listing] or [{}]

            return types.SimpleNamespace(paginate=paginate)

        def download_file(self, bucket, key, dest, Config):
            downloaded.append(key)
            Path(dest).write_bytes(objects[key])

    transfer = types.ModuleType("boto3.s3.transfer")
    transfer.TransferConfig = lambda **kw: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=lambda name: Client()))
    monkeypatch.setitem(sys.modules, "boto3.s3", types.ModuleType("boto3.s3"))
    monkeypatch.setitem(sys.modules, "boto3.s3.transfer", transfer)
    return downloaded


def test_an_s3_checkpoint_is_the_files_directly_under_its_prefix(
    build_artifact, tmp_path, monkeypatch
):
    objects = {
        "ckpt/e2b/config.json": b"{}",
        "ckpt/e2b/model.safetensors": b"w",
        "ckpt/e2b/sub/x": b"no",
        "ckpt/e4b/extra.json": b"no",
        "ckpt/e4b/quant/quant.json": b"another checkpoint's",
    }
    _s3(monkeypatch, objects)
    d, commit = build_artifact.fetch("s3://b/ckpt/e2b", None, tmp_path)
    assert commit is None
    assert sorted(p.name for p in d.iterdir()) == ["config.json", "model.safetensors"]
    with pytest.raises(SystemExit, match="nothing under"):
        build_artifact.fetch("s3://b/ckpt/none", None, tmp_path)


def _hub(monkeypatch, files, lfs):
    """huggingface_hub over a repository of `files`, `lfs` naming the LFS files' records; returns
    the revisions that are downloaded."""
    siblings = [types.SimpleNamespace(rfilename=n, lfs=lfs.get(n)) for n in files]
    downloaded = []

    def snapshot_download(repo, revision, local_dir):
        downloaded.append(revision)
        for n, b in files.items():
            (Path(local_dir) / n).write_bytes(b)

    info = types.SimpleNamespace(sha="c" * 40, siblings=siblings)
    hub = types.SimpleNamespace(
        HfApi=lambda: types.SimpleNamespace(model_info=lambda repo, revision, files_metadata: info),
        snapshot_download=snapshot_download,
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    return downloaded


def test_a_hub_checkpoint_is_pinned_to_its_commit_and_checked_against_its_hashes(
    build_artifact, tmp_path, monkeypatch
):
    files = {"config.json": b"{}", "model.safetensors": b"weights"}
    lfs = types.SimpleNamespace(sha256=hashlib.sha256(files["model.safetensors"]).hexdigest())
    downloaded = _hub(monkeypatch, files, {"model.safetensors": lfs})
    assert build_artifact.fetch("org/model", "main", tmp_path / "a")[1] == "c" * 40
    assert downloaded == ["c" * 40]  # the resolved commit, not the branch
    lfs.sha256 = "0" * 64
    with pytest.raises(SystemExit, match="does not have the sha256 the Hub records"):
        build_artifact.fetch("org/model", "main", tmp_path / "b")


def test_a_checkpoint_with_another_digest_is_refused_before_conversion(
    build_artifact, tmp_path, monkeypatch
):
    """The digest covers every top-level file, dotfiles included, in code-point order of the
    names."""
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    files = {
        "b.json": b"{}",
        "a.safetensors": b"weights",
        "README.md": b"#",
        ".gitattributes": b"*",
    }
    for name, data in files.items():
        (ckpt / name).write_bytes(data)
    order = [".gitattributes", "README.md", "a.safetensors", "b.json"]
    lines = "".join(f"{hashlib.sha256(files[n]).hexdigest()}  {n}\n" for n in order)
    assert build_artifact.manifest_digest(ckpt) == hashlib.sha256(lines.encode()).hexdigest()
    llama = tmp_path / "llama"
    llama.mkdir()
    (llama / "LLAMA_CPP_REV").write_text("f" * 40 + "\n")
    argv = ["build_artifact.py", str(ckpt), str(tmp_path / "out"), "--llama-cpp", str(llama),
            "--quantize", "/bin/false", "--expect-digest", "0" * 64, "--work", str(tmp_path)]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="manifest digest is"):
        build_artifact.main()
    assert not (tmp_path / "out").exists()  # refused before anything was converted


@pytest.mark.parametrize(
    ("config", "error", "match"),
    [
        # A v1 model checkpoint is named as one, with where to serve it instead.
        ("strands_decider_config.json", SystemExit, r"is a v1 model checkpoint.*v0\.5\.0"),
        (None, FileNotFoundError, r"decision_config\.json"),
    ],
)
def test_a_checkpoint_without_a_decision_config_is_refused_before_conversion(
    build_artifact, tmp_path, monkeypatch, config, error, match
):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "tokenizer.json").write_text("{}")
    if config:
        (ckpt / config).write_text("{}")
    llama = tmp_path / "llama"
    llama.mkdir()
    (llama / "LLAMA_CPP_REV").write_text("f" * 40 + "\n")
    argv = ["build_artifact.py", str(ckpt), str(tmp_path / "out"), "--llama-cpp", str(llama),
            "--quantize", "/bin/false", "--work", str(tmp_path)]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(error, match=match):
        build_artifact.main()
    assert not (tmp_path / "out").exists()  # refused before anything was converted


@pytest.mark.parametrize("ingress", ["local", "hub", "s3"])
def test_a_quantized_checkpoint_is_refused_and_an_ordinary_one_converted(
    build_artifact, tmp_path, monkeypatch, ingress
):
    """The converter reads the original weights beside quant/, and decision_config.json holds the
    temperature fitted for the quantized ones: together they are neither checkpoint."""
    from decision_support import model_checkpoint

    made = model_checkpoint(tmp_path / "made", decision={"inputs": ["text"]})
    llama = tmp_path / "llama"
    llama.mkdir()
    (llama / "LLAMA_CPP_REV").write_text("f" * 40 + "\n")
    ran = []

    def tools(*cmd):  # the external converter and llama-quantize
        ran.append(cmd)
        out = cmd[cmd.index("--outfile") + 1] if "--outfile" in cmd else cmd[2]
        Path(out).write_bytes(b"gguf")

    monkeypatch.setattr(build_artifact, "_run", tools)
    monkeypatch.setattr(build_artifact, "lazy_ranges", lambda path: [])

    def build(name):
        files = {str(p.relative_to(made)): p.read_bytes() for p in made.rglob("*") if p.is_file()}
        checkpoint, downloaded = str(made), []
        if ingress == "s3":
            checkpoint = "s3://b/ckpt"
            downloaded = _s3(monkeypatch, {f"ckpt/{n}": b for n, b in files.items()})
        elif ingress == "hub":
            checkpoint = "org/model"
            downloaded = _hub(monkeypatch, files, {})
        out = tmp_path / name
        argv = ["build_artifact.py", checkpoint, str(out), "--llama-cpp", str(llama),
                "--quantize", "llama-quantize", "--work", str(tmp_path / f"{name}-work")]  # fmt: skip
        monkeypatch.setattr(sys, "argv", argv)
        return out, downloaded

    out, _ = build("ordinary")
    build_artifact.main()
    assert len(ran) == 2 and (out / "artifact.json").is_file()
    config = (made / "decision_config.json").read_bytes()
    assert (out / "decision_config.json").read_bytes() == config

    ran.clear()
    (made / "quant").mkdir()
    (made / "quant" / "weights.safetensors").write_bytes(b"codes")
    for quant_json in (False, True):  # an upload that lost quant.json is no ordinary checkpoint
        if quant_json:
            (made / "quant" / "quant.json").write_text("{}")
        out, downloaded = build(f"quantized-{quant_json}")
        with pytest.raises(SystemExit, match="has a quant/ folder"):
            build_artifact.main()
        assert not ran and not downloaded and not out.exists()


def test_a_partial_download_of_a_quantized_checkpoint_is_refused(build_artifact, tmp_path):
    from hub_support import local_hub

    source = tmp_path / "source"
    (source / "quant").mkdir(parents=True)
    (source / "config.json").write_text("{}")
    (source / "quant" / "quant.json").write_text("{}")
    with local_hub(source, tmp_path / "cache") as hub:
        hub.download("--exclude", "quant/*")
        hub.download("config.json", "--local-dir", str(tmp_path / "local"))
    with pytest.raises(SystemExit, match="has a quant/ folder"):
        build_artifact.fetch(str(hub.snapshot), None, tmp_path)
    with pytest.raises(SystemExit, match=r"cannot tell .*`hf download"):
        build_artifact.fetch(str(tmp_path / "local"), None, tmp_path)


def test_a_refresh_that_left_a_quant_folder_behind_is_refused(build_artifact, tmp_path):
    from hub_support import local_hub

    local = str(tmp_path / "local")
    for commit, files in (
        ("a" * 40, ["config.json", "quant/quant.json"]),
        ("b" * 40, ["config.json"]),
    ):
        source = tmp_path / commit
        for name in files:
            (source / name).parent.mkdir(parents=True, exist_ok=True)
            (source / name).write_text("{}")
        with local_hub(source, tmp_path / "cache", commit) as hub:
            hub.download("--local-dir", local)
    with pytest.raises(SystemExit, match=r"mixes the files .*`hf download"):
        build_artifact.fetch(local, None, tmp_path)
