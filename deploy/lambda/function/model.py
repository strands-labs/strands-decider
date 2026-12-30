"""The image's model checkpoint, loaded into llama.cpp once per execution environment, as the
Backend the core's `evaluate` runs. handler.py serves it."""

from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from strands_decider.backends.llama_cpp import LlamaCppBackend
from strands_decider.core import (
    DecisionConfig,
    RenderedImage,
    Request,
    evaluate,
    load_readout,
    load_tokenizer,
)
from strands_decider.core.config import IMAGE

_log = logging.getLogger("decider")

_LIBRARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libdecider.so")
_READ_CHUNK = 16 << 20
_WARM_UP = {"state": "Warm up.", "questions": {"q": {"type": "noul", "instructions": "?"}}}
# A 64x64 white PNG, for the image warm-up.
_WARM_UP_IMAGE = (
    "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAATUlEQVR42u3PQQ0AAAgEILV/5zOFDzdoQCepz6aeEx"
    "AQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQELi3cqoDfaKuZM4AAAAASUVORK5CYII="
)


class Model:
    """The checkpoint's config, readout and tokenizer, and llama.cpp on its GGUFs behind the request
    limit."""

    def __init__(self, model_dir: str, max_request_tokens: int | None):
        started = time.perf_counter()
        with open(os.path.join(model_dir, "artifact.json"), encoding="utf-8") as f:
            artifact = json.load(f)
        self.name = artifact["model_name"]
        self.config = DecisionConfig.load(model_dir)
        self.weight = load_readout(model_dir)
        self.tokenizer = load_tokenizer(model_dir)
        self.max_request_tokens = max_request_tokens
        gguf = os.path.join(model_dir, "model.gguf")
        mmproj = os.path.join(model_dir, "mmproj.gguf") if IMAGE in self.config.inputs else None
        for path in (gguf, mmproj):
            if path:
                _prefetch(path)
        _log.info("model read in %.1f s", time.perf_counter() - started)
        self.llama = LlamaCppBackend(_LIBRARY, gguf, mmproj=mmproj)
        if mmproj:
            # mtmd has read the vision tower into its own buffers, so its pages in the page
            # cache, which Lambda counts as memory used, aren't needed.
            _drop_from_page_cache(mmproj)
        # The first forward's one-time costs, paid before the first request, outside the limit.
        warm_ups = [_WARM_UP, {**_WARM_UP, "images": [_WARM_UP_IMAGE]}] if mmproj else [_WARM_UP]
        for warm_up in warm_ups:
            request = Request.model_validate(warm_up)
            evaluate(request, self.tokenizer, self.weight, self.config, self.llama)
        # The per-layer embedding table is read a few rows at a time; after the prefetch those rows
        # come back quickly without the table staying in the page cache. An environment restored
        # from a SnapStart snapshot reads them from the image again (README.md, SnapStart).
        for start, end in artifact["lazy_ranges"]:
            _drop_from_page_cache(gguf, start, end - start)
        _log.info("model ready in %.1f s", time.perf_counter() - started)

    def forward(
        self, state: list[int], questions: list[list[int]], images: tuple[RenderedImage, ...] = ()
    ) -> np.ndarray:
        """llama.cpp's forward, refusing a request that forwards more than `max_request_tokens`
        tokens before it decodes an image or runs a token."""
        n = len(state) + sum(map(len, questions))
        if self.max_request_tokens and n > self.max_request_tokens:
            raise ValueError(
                f"request of {n} tokens (the state's {len(state)} once, then its questions) "
                f"exceeds the limit of {self.max_request_tokens} tokens per request"
            )
        return self.llama.forward(state, questions, images)

    def evaluate(self, request: Request) -> dict[str, Any]:
        return evaluate(
            request, self.tokenizer, self.weight, self.config, self, model_name=self.name
        )

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "model": self.name,
            "inputs": list(self.config.inputs),
            "max_length": self.config.max_length_validated,
            "max_request_tokens": self.max_request_tokens,
        }


def _prefetch(path: str, readers: int = 32) -> None:
    """Reads a file into the page cache with many readers at once, because Lambda fetches an
    image's files lazily, and one reader in file order, as llama.cpp reads, is slow in a new
    environment."""
    fd = os.open(path, os.O_RDONLY)

    def read(start: int) -> None:  # in 4 MiB blocks, each dropped once read
        for offset in range(start, min(start + _READ_CHUNK, size), 4 << 20):
            os.pread(fd, 4 << 20, offset)

    try:
        size = os.fstat(fd).st_size
        with ThreadPoolExecutor(readers) as pool:
            list(pool.map(read, range(0, size, _READ_CHUNK)))
    finally:
        os.close(fd)


def _drop_from_page_cache(path: str, offset: int = 0, length: int = 0) -> None:
    """Drops a file's pages, or `length` bytes of them from `offset` (0: to the end), from the page
    cache. Pages a process has mapped and touched stay."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
