"""The image's model checkpoint, loaded into llama.cpp once per execution environment, as the
DecisionEngine `ask` and `serve` answer with. handler.py serves it."""

from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

from strands_decider.backends.llama_cpp import LlamaCppBackend
from strands_decider.core import DecisionConfig, Request, evaluate, load_readout, load_tokenizer
from strands_decider.core.config import IMAGE
from strands_decider.decision import DecisionEngine

_log = logging.getLogger("decider")

_LIBRARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libdecider.so")
_READ_CHUNK = 16 << 20
_WARM_UP = {"state": "Warm up.", "questions": {"q": {"type": "noul", "instructions": "?"}}}
# A 64x64 white PNG, for the image warm-up.
_WARM_UP_IMAGE = (
    "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAATUlEQVR42u3PQQ0AAAgEILV/5zOFDzdoQCepz6aeEx"
    "AQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQELi3cqoDfaKuZM4AAAAASUVORK5CYII="
)


def load(model_dir: str, max_request_tokens: int | None) -> DecisionEngine:
    """The checkpoint's config, readout and tokenizer, and llama.cpp on its GGUFs, as an engine
    that refuses a request forwarding more than `max_request_tokens` tokens (None: no limit)."""
    started = time.perf_counter()
    with open(os.path.join(model_dir, "artifact.json"), encoding="utf-8") as f:
        artifact = json.load(f)
    config = DecisionConfig.load(model_dir)
    weight = load_readout(model_dir)
    tokenizer = load_tokenizer(model_dir)
    gguf = os.path.join(model_dir, "model.gguf")
    mmproj = os.path.join(model_dir, "mmproj.gguf") if IMAGE in config.inputs else None
    for path in (gguf, mmproj):
        if path:
            _prefetch(path)
    _log.info("model read in %.1f s", time.perf_counter() - started)
    llama = LlamaCppBackend(
        _LIBRARY, gguf, mmproj=mmproj, dtype=artifact.get("quantization", "gguf")
    )
    if mmproj:
        # mtmd has read the vision tower into its own buffers, so its pages in the page cache,
        # which Lambda counts as memory used, aren't needed.
        _drop_from_page_cache(mmproj)
    # The first forward's one-time costs, paid on the backend before the first request, so that
    # no request limit applies to them.
    warm_ups = [_WARM_UP, {**_WARM_UP, "images": [_WARM_UP_IMAGE]}] if mmproj else [_WARM_UP]
    for warm_up in warm_ups:
        evaluate(Request.model_validate(warm_up), tokenizer, weight, config, llama)
    # The per-layer embedding table is read a few rows at a time; after the prefetch those rows
    # come back quickly without the table staying in the page cache.
    for start, end in artifact["lazy_ranges"]:
        _drop_from_page_cache(gguf, start, end - start)
    engine = DecisionEngine(
        llama,
        tokenizer,
        config,
        weight,
        model_name=artifact["model_name"],
        max_request_tokens=max_request_tokens,
    )
    _log.info("model ready in %.1f s", time.perf_counter() - started)
    return engine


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
