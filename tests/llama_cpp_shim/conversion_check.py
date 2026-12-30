"""The tiny checkpoint converted with native/llama_cpp/convert.py, the image build's converter
and vision-only mmproj step, in f32, and the conversion checked: the vision-only mmproj is the
converter's vision tower byte for byte, without the audio tower or its keys, and preprocesses as
the image processor does; lazy_ranges finds the per-layer embedding table.
"""

from __future__ import annotations

from pathlib import Path

# native/llama_cpp, on sys.path (tests/test_llama_cpp_shim.py and the Dockerfile put it there).
from convert import convert as convert_checkpoint
from gguf_files import check_mmproj, is_audio_key, is_audio_tensor, lazy_ranges


def convert(llama_cpp: Path, ckpt: Path, out: Path) -> tuple[Path, Path, Path]:
    """The decoder and the vision-only mmproj, both f32, and the converter's own full mmproj.
    convert.py's preprocessing check is check_conversion's to report, so a mismatch is a failure
    in the report rather than an exception here."""
    files = convert_checkpoint(
        llama_cpp, ckpt, out, decoder="f32", vision="f32", keep_full_mmproj=True, check=False
    )
    return files["model.gguf"], files["mmproj-full.gguf"], files["mmproj.gguf"]


def check_conversion(ckpt, gguf_path, full, mmproj, failures) -> dict:
    """What `convert` made, measured; what misses is added to `failures`."""
    import gguf

    converted, vision = gguf.GGUFReader(full), gguf.GGUFReader(mmproj)
    if not any(is_audio_tensor(t.name) for t in converted.tensors):
        failures.append("the converter's mmproj has no audio tower to leave out")
    want = {t.name: t.data.tobytes() for t in converted.tensors if not is_audio_tensor(t.name)}
    if {t.name: t.data.tobytes() for t in vision.tensors} != want:
        failures.append("the vision-only mmproj is not the converter's vision tower, byte for byte")
    if any(is_audio_key(k) for k in vision.fields):
        failures.append("the vision-only mmproj keeps audio keys")
    try:
        check_mmproj(mmproj, ckpt)
    except ValueError as e:
        failures.append(str(e))
    ranges, size = lazy_ranges(gguf_path), gguf_path.stat().st_size
    if len(ranges) != 1 or not 0 < ranges[0][0] < ranges[0][1] <= size:
        failures.append(f"lazy_ranges gives {ranges} for a {size}-byte GGUF")
    return {
        "mmproj_tensors": [len(converted.tensors), len(vision.tensors)],
        "lazy_ranges": ranges,
    }
