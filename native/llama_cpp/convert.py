"""A model checkpoint with a decision_config.json converted to the GGUFs the llama.cpp backend
(strands_decider.backends.llama_cpp) runs, with llama.cpp's own convert_hf_to_gguf.py:

    model.gguf   the decoder: with `quantize`, to BF16 and then `llama-quantize` to `decoder`
                 (Q8_0, as the Lambda image builds it); without, at the converter's own
                 `--outtype decoder` (f32, as the shim check converts)
    mmproj.gguf  for `vision`: the vision tower and its projection without the audio tower
                 (gguf_files.vision_only), checked to preprocess as the checkpoint's image
                 processor does

`llama_cpp` is the patched llama.cpp tree build.sh builds, whose gguf-py the caller puts on
sys.path (`use_gguf_py`). deploy/lambda/scripts/build_artifact.py and
tests/llama_cpp_shim/conversion_check.py convert with it.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from gguf_files import check_mmproj, vision_only


def use_gguf_py(llama_cpp: Path) -> None:
    """Puts the tree's own gguf-py first on sys.path: the version its converter writes with."""
    sys.path.insert(0, str(llama_cpp / "gguf-py"))


def _run(*cmd: str | Path) -> None:
    print("+", " ".join(map(str, cmd)), flush=True)
    started = time.time()
    subprocess.run([str(c) for c in cmd], check=True)
    print(f"  {time.time() - started:.0f} s", flush=True)


def convert(
    llama_cpp: Path,
    ckpt: Path,
    out: Path,
    *,
    decoder: str,
    vision: str | None,
    name: str | None = None,
    quantize: Path | None = None,
    tmp: Path | None = None,
    keep_full_mmproj: bool = False,
    check: bool = True,
) -> dict[str, Path]:
    """The GGUFs, by file name, in `out`. Intermediate files go to `tmp` (`out` by default) and
    are removed, except the converter's own mmproj with the audio tower, `mmproj-full.gguf`, with
    `keep_full_mmproj`. A converter or llama-quantize that fails raises CalledProcessError, and,
    with `check`, an mmproj that preprocesses otherwise than the checkpoint, ValueError."""
    out.mkdir(parents=True, exist_ok=True)
    tmp = tmp or out
    script = (sys.executable, llama_cpp / "convert_hf_to_gguf.py", ckpt)
    named = ("--model-name", name) if name else ()
    files = {"model.gguf": out / "model.gguf"}
    if quantize is None:
        _run(*script, *named, "--outtype", decoder, "--outfile", files["model.gguf"])
    else:
        bf16 = tmp / "model-bf16.gguf"
        _run(*script, *named, "--outtype", "bf16", "--outfile", bf16)
        _run(quantize, bf16, files["model.gguf"], decoder, str(os.cpu_count() or 1))
        bf16.unlink()
    if vision is not None:
        files["mmproj.gguf"] = out / "mmproj.gguf"
        full = tmp / "mmproj-full.gguf"
        _run(*script, *named, "--mmproj", "--outtype", vision, "--outfile", full)
        vision_only(full, files["mmproj.gguf"])
        if keep_full_mmproj:
            files["mmproj-full.gguf"] = full
        else:
            full.unlink()
        if check:
            check_mmproj(files["mmproj.gguf"], ckpt)
    return files
