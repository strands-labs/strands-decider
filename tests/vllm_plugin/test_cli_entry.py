"""The `strands-decider serve-vllm` Typer command: happy path and the missing-extra hint."""

from __future__ import annotations

import sys

import pytest
from typer.testing import CliRunner

from strands_decider.cli import app


def test_serve_vllm_invokes_server(monkeypatch, checkpoint):
    """Typer flag surface maps onto the argparse.Namespace the vllm server expects."""
    captured: dict = {}

    def fake_serve(ns):
        captured["ns"] = ns

    import strands_decider.vllm.server as vllm_server

    monkeypatch.setattr(vllm_server, "serve", fake_serve)

    result = CliRunner().invoke(
        app,
        [
            "serve-vllm",
            checkpoint,
            "--host",
            "0.0.0.0",
            "--port",
            "8080",
            "--served-model-name",
            "my-model",
            "--max-length",
            "4096",
            "--gpu-memory-utilization",
            "0.95",
            "--tensor-parallel-size",
            "2",
            "--data-parallel-size",
            "4",
            "--limit-concurrency",
            "64",
        ],
    )
    assert result.exit_code == 0, result.output
    ns = captured["ns"]
    assert ns.model == checkpoint
    assert ns.host == "0.0.0.0"
    assert ns.port == 8080
    assert ns.served_model_name == "my-model"
    assert ns.max_length == 4096
    assert ns.gpu_memory_utilization == 0.95
    assert ns.tensor_parallel_size == 2
    assert ns.data_parallel_size == 4
    assert ns.limit_concurrency == 64


class _BlockVllmServer:
    """Meta path finder that makes `from .vllm.server import serve` raise ModuleNotFoundError.

    The serve-vllm command attributes a missing `vllm` extra to the `name` field on the error;
    raising with `name="vllm"` matches the shape pip would produce if the extra were absent.
    """

    def find_spec(self, name, path, target=None):
        if name == "strands_decider.vllm.server":
            raise ModuleNotFoundError("No module named 'vllm'", name="vllm")
        return None


@pytest.mark.parametrize(
    "platform, expected_hint",
    [
        ("linux", "pip install 'strands-decider[vllm]'"),
        ("darwin", "[vllm] extra is Linux-only"),
        ("win32", "[vllm] extra is Linux-only"),
    ],
)
def test_missing_vllm_prints_platform_aware_hint(monkeypatch, checkpoint, platform, expected_hint):
    """The command exits 2 with a Linux-specific install hint, or a redirect on other platforms."""
    monkeypatch.delitem(sys.modules, "strands_decider.vllm.server", raising=False)
    monkeypatch.setattr(sys, "meta_path", [_BlockVllmServer(), *sys.meta_path])
    monkeypatch.setattr(sys, "platform", platform)

    result = CliRunner().invoke(app, ["serve-vllm", checkpoint])
    assert result.exit_code == 2
    assert "the vllm extra is not installed" in result.output
    assert expected_hint in result.output
