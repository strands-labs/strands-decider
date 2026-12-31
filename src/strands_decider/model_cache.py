"""The directory the decider downloads Hub models into, apart from the default Hugging Face cache.

Every download in the package goes through `snapshot_download` here, so `list_models` and
`delete_models` see exactly what the decider downloaded, and never a model another tool did.
The directory has the Hub cache layout (`models--org--name/...`).
"""

from __future__ import annotations

import os

import huggingface_hub
from huggingface_hub import CachedRepoInfo, CacheNotFound, DeleteCacheStrategy, scan_cache_dir

DEFAULT_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "strands-decider", "hub")


def snapshot_download(
    repo_id: str, revision: str | None = None, cache_dir: str | None = None
) -> str:
    """Hub model repo `repo_id` at `revision`, downloaded into `cache_dir` (default
    DEFAULT_CACHE_DIR): the local snapshot directory."""
    return str(
        huggingface_hub.snapshot_download(
            repo_id, revision=revision, cache_dir=cache_dir or DEFAULT_CACHE_DIR
        )
    )


def list_models(cache_dir: str | None = None) -> list[CachedRepoInfo]:
    """The model repos in `cache_dir` (default DEFAULT_CACHE_DIR), by repo id. None when the
    directory does not exist yet."""
    try:
        info = scan_cache_dir(cache_dir or DEFAULT_CACHE_DIR)
    except CacheNotFound:
        return []
    return sorted((r for r in info.repos if r.repo_type == "model"), key=lambda r: r.repo_id)


def delete_models(repo_id: str | None, cache_dir: str | None = None) -> DeleteCacheStrategy:
    """The plan to delete every cached revision of `repo_id`, or of every model when `repo_id` is
    None, from `cache_dir` (default DEFAULT_CACHE_DIR): its `expected_freed_size_str` says what it
    frees, and `execute()` deletes. Raises KeyError if nothing to delete is cached there."""
    try:
        info = scan_cache_dir(cache_dir or DEFAULT_CACHE_DIR)
    except CacheNotFound:
        info = None
    repos = [
        r
        for r in (info.repos if info else ())
        if r.repo_type == "model" and repo_id in (None, r.repo_id)
    ]
    if info is None or not repos:
        raise KeyError(f"{repo_id or 'no models'}: not in {cache_dir or DEFAULT_CACHE_DIR}")
    return info.delete_revisions(*(rev.commit_hash for r in repos for rev in r.revisions))
