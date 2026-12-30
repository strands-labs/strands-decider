"""The llama.cpp shim, compiled and run, held to transformers (tests/llama_cpp_shim/shim_check.py).

It needs a llama.cpp tree built by native/llama_cpp/build.sh, and torch,
transformers, safetensors, sentencepiece and Pillow; no GPU, no download. Without them it skips,
unless STRANDS_DECIDER_REQUIRE_SHIM=1 (CI) makes that a failure:

    sh native/llama_cpp/build.sh /tmp/llama.cpp /tmp/llama-build
    STRANDS_DECIDER_LLAMA_CPP=/tmp/llama.cpp STRANDS_DECIDER_LLAMA_LIB=/tmp/llama-build/libdecider.so \\
        python -m pytest tests/test_llama_cpp_shim.py
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT / "tests" / "llama_cpp_shim"
NATIVE = ROOT / "native" / "llama_cpp"
SRC = os.environ.get("STRANDS_DECIDER_LLAMA_CPP")
LIB = os.environ.get("STRANDS_DECIDER_LLAMA_LIB")
REQUIRED = os.environ.get("STRANDS_DECIDER_REQUIRE_SHIM") == "1"


def test_the_shim_is_the_reference(tmp_path, monkeypatch):
    if not (SRC and LIB):
        if REQUIRED:
            pytest.fail("STRANDS_DECIDER_REQUIRE_SHIM=1 but no llama.cpp build was given")
        pytest.skip("set STRANDS_DECIDER_LLAMA_CPP and _LIB to a build")
    for module in ("torch", "transformers", "safetensors", "sentencepiece", "PIL"):
        if REQUIRED:
            importlib.import_module(module)
        else:
            pytest.importorskip(module)
    monkeypatch.syspath_prepend(str(NATIVE))
    monkeypatch.syspath_prepend(str(CHECKS))
    monkeypatch.syspath_prepend(str(Path(SRC) / "gguf-py"))
    report = importlib.import_module("shim_check").run(Path(SRC), Path(LIB), tmp_path)
    print(json.dumps(report, indent=1, default=str))
    assert report["failures"] == []
