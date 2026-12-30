"""llama.cpp as a decision backend (strands_decider.decision.DecisionBackend), through the C shim
in deploy/lambda/function/shim.c.

The decoder is a GGUF and, for images, the vision tower an mmproj GGUF. The shim decodes the
state once, its text and image rows as one non-causal batch, then each question on top of it
under prefix_bidir with no sliding window, and returns each question's final-norm hidden state at
its last token for the core's readout:

    backend = LlamaCppBackend("libdecider.so", "model.gguf", mmproj="mmproj.gguf")
    engine = DecisionEngine(backend, load_tokenizer(ckpt), DecisionConfig.load(ckpt),
                            load_readout(ckpt), model_name="...")

Torch-free: numpy and Pillow.
"""

from __future__ import annotations

import ctypes
import os
import threading
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.codes import CONTROL_TOKEN_IDS
from ..core.images import IMAGE_SOFT, MAX_SOFT_TOKENS
from ..core.runtime import NO_VISION
from ..refusals import RequestRefused
from .images import image_pixels

if TYPE_CHECKING:
    from ..core.prompt import RenderedImage

_P, _S, _N = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int
_I, _F, _D = ctypes.POINTER(_N), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double)
# The shim's functions: their parameters and result. A call that fails returns what failed.
_SHIM = {
    "sd_load": ([_S, _N, _I, _I], _P),
    "sd_free": ([_P], None),
    "sd_load_vision": ([_P, _S, _N], _S),
    "sd_encode_image": ([_P, _S, _N, _N, _N, _F], _S),
    "sd_forward": ([_P, _I, _N, _N, _F, _N, _I, _I, _N, _F, _D], _S),
}


def _ints(xs: list[int]) -> Any:
    return (ctypes.c_int * len(xs))(*xs)


def _check(err: bytes | None, what: str) -> None:
    if err:
        raise RuntimeError(f"{what}: {err.decode()}")


class LlamaCppBackend:
    """A model checkpoint's decoder on llama.cpp; without `mmproj` it serves text only. Calls
    run one at a time, since each uses every thread. `last_timings` holds the last call's
    milliseconds. `dtype` names the GGUFs' type, which the health check reports."""

    def __init__(
        self,
        library: str | os.PathLike[str],
        model: str | os.PathLike[str],
        *,
        mmproj: str | os.PathLike[str] | None = None,
        threads: int | None = None,
        dtype: str = "gguf",
    ):
        lib = ctypes.CDLL(os.fspath(library))
        for name, (argtypes, restype) in _SHIM.items():
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = argtypes, restype
        self._lib = lib
        self._lock = threading.Lock()
        self.dtype = dtype
        self.last_timings: dict[str, Any] = {}
        n_embd, n_embd_inp = ctypes.c_int(), ctypes.c_int()
        self._handle = lib.sd_load(
            os.fsencode(model),
            threads or os.cpu_count() or 1,
            ctypes.byref(n_embd),
            ctypes.byref(n_embd_inp),
        )
        if not self._handle:
            raise RuntimeError(f"llama.cpp could not load {os.fspath(model)}")
        self._n_embd, self._n_embd_inp = n_embd.value, n_embd_inp.value
        self._vision = mmproj is not None
        if mmproj is not None:
            err = lib.sd_load_vision(self._handle, os.fsencode(mmproj), MAX_SOFT_TOKENS)
            if err:
                self.close()
                _check(err, f"llama.cpp could not load the vision tower {os.fspath(mmproj)}")

    @property
    def takes_images(self) -> bool:
        """Whether a vision tower is loaded."""
        return self._vision

    def describe(self) -> dict[str, Any]:
        return {"backend": "llama.cpp", "device": "cpu", "dtype": self.dtype}

    def close(self) -> None:
        with self._lock:
            if self._handle:
                self._lib.sd_free(self._handle)
                self._handle = None

    def forward(
        self,
        state: list[int],
        questions: list[list[int]],
        images: tuple[RenderedImage, ...] = (),
    ) -> np.ndarray:
        """Each question run after the shared state under prefix_bidir, read at its last token:
        [len(questions), n_embd] float32. An image whose pixels don't decode is a RequestRefused,
        raised before any token runs."""
        if images and not self._vision:
            raise RequestRefused(NO_VISION)
        with self._lock:
            self.last_timings = {"images": []}
            embd = self._image_rows(images)
            out = np.empty((len(questions), self._n_embd), dtype=np.float32)
            ms = (ctypes.c_double * (len(questions) + 2))()
            err = self._lib.sd_forward(
                self._handle, _ints(state), len(state), CONTROL_TOKEN_IDS[IMAGE_SOFT],
                embd.ctypes.data_as(_F), len(embd),
                _ints([t for q in questions for t in q]), _ints([len(q) for q in questions]),
                len(questions), out.ctypes.data_as(_F), ms,
            )  # fmt: skip
            _check(err, "sd_forward")
            self.last_timings.update(context_ms=ms[0], state_ms=ms[1], question_ms=ms[2:])
        return out

    def _image_rows(self, images: tuple[RenderedImage, ...]) -> np.ndarray:
        """The images' soft-token rows end to end, [placeholders, n_embd_inp]; a file the request
        repeats is encoded once."""
        if not images:
            return np.empty((0, self._n_embd_inp), dtype=np.float32)
        rows: dict[str, np.ndarray] = {}
        for im in images:
            if im.sha256 not in rows:
                rows[im.sha256] = self._encode(im)
        return np.concatenate([rows[im.sha256] for im in images])

    def _encode(self, image: RenderedImage) -> np.ndarray:
        """One image through the vision tower: its N soft-token rows."""
        started = time.perf_counter()
        pixels = image_pixels(image)
        prepared = time.perf_counter()
        out = np.empty((image.tokens, self._n_embd_inp), dtype=np.float32)
        err = self._lib.sd_encode_image(
            self._handle, pixels.tobytes(), pixels.width, pixels.height, image.tokens,
            out.ctypes.data_as(_F),
        )  # fmt: skip
        _check(err, f"the vision tower, on a {pixels.width} x {pixels.height} image")
        self.last_timings["images"].append({
            "size": list(pixels.size),
            "prepare_ms": (prepared - started) * 1000,
            "encode_ms": (time.perf_counter() - prepared) * 1000,
        })  # fmt: skip
        return out
