"""The Lambda image build (deploy/lambda/scripts/build_artifact.py): what it fetches, and the
checkpoints it refuses before converting anything."""

from __future__ import annotations

import hashlib
import importlib
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "deploy" / "lambda" / "scripts"
NATIVE = ROOT / "native" / "llama_cpp"  # convert.py and gguf_files.py, which build_artifact imports


@pytest.fixture
def build_artifact(monkeypatch):
    monkeypatch.syspath_prepend(str(NATIVE))
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return importlib.import_module("build_artifact")


def test_an_s3_checkpoint_is_the_files_directly_under_its_prefix(
    build_artifact, tmp_path, monkeypatch
):
    objects = {
        "ckpt/e2b/config.json": b"{}",
        "ckpt/e2b/model.safetensors": b"w",
        "ckpt/e2b/sub/x": b"no",
        "ckpt/e4b/extra.json": b"no",
    }

    class Client:
        def get_paginator(self, name):
            def paginate(Bucket, Prefix):
                listing = [
                    {"Key": k, "Size": len(v)} for k, v in objects.items() if k.startswith(Prefix)
                ]
                return [{"Contents": listing}]

            return types.SimpleNamespace(paginate=paginate)

        def download_file(self, bucket, key, dest, Config):
            Path(dest).write_bytes(objects[key])

    transfer = types.ModuleType("boto3.s3.transfer")
    transfer.TransferConfig = lambda **kw: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=lambda name: Client()))
    monkeypatch.setitem(sys.modules, "boto3.s3", types.ModuleType("boto3.s3"))
    monkeypatch.setitem(sys.modules, "boto3.s3.transfer", transfer)
    d, commit = build_artifact.fetch("s3://b/ckpt/e2b", None, tmp_path)
    assert commit is None
    assert sorted(p.name for p in d.iterdir()) == ["config.json", "model.safetensors"]


def test_a_hub_checkpoint_is_pinned_to_its_commit_and_checked_against_its_hashes(
    build_artifact, tmp_path, monkeypatch
):
    files = {"config.json": b"{}", "model.safetensors": b"weights"}
    lfs = types.SimpleNamespace(sha256=hashlib.sha256(files["model.safetensors"]).hexdigest())
    siblings = [types.SimpleNamespace(rfilename="config.json", lfs=None),
                types.SimpleNamespace(rfilename="model.safetensors", lfs=lfs)]  # fmt: skip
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
