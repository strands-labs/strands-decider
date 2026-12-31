"""A Hugging Face Hub on this machine with one model repo, `org/m` at one commit, for tests that
need what the real `hf download` leaves on disk. `download` runs it against this Hub."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = "org/m"
COMMIT = "c" * 40


class LocalHub:
    def __init__(self, url: str, cache: Path, commit: str):
        self.url, self.cache = url, cache
        self.repo = cache / "models--org--m"
        self.snapshot = self.repo / "snapshots" / commit

    def download(self, *args: str, command: list[str] | None = None) -> None:
        """Run `hf download org/m *args`, or `command`, an `hf` command line."""
        hf = Path(sys.executable).with_name("hf")
        argv = command or ["hf", "download", REPO, *args]
        assert argv[0] == "hf"
        env = {**os.environ, "HF_ENDPOINT": self.url, "HF_HUB_CACHE": str(self.cache),
               "HF_HUB_OFFLINE": "0", "HF_HUB_DISABLE_TELEMETRY": "1", "NO_PROXY": "*"}  # fmt: skip
        ran = subprocess.run([hf, *argv[1:]], env=env, capture_output=True, text=True, timeout=120)
        assert ran.returncode == 0, ran.stdout + ran.stderr

    def forget_the_file_list(self, local_dir: str | None = None) -> None:
        """Leave the cache, or `local_dir`, as a download by huggingface_hub before 1.22 does."""
        shutil.rmtree(
            (Path(local_dir, ".cache", "huggingface") if local_dir else self.repo) / "trees"
        )


@contextmanager
def local_hub(source: Path, cache: Path, commit: str = COMMIT) -> Iterator[LocalHub]:
    """The Hub whose repo has the files of directory `source`, read at each request, at `commit`."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = self.path.partition("?")[0]
            if path.startswith(f"/api/models/{REPO}/tree/"):
                files = [p for p in source.rglob("*") if p.is_file()]
                tree = [
                    {"type": "file", "path": p.relative_to(source).as_posix(),
                     "size": p.stat().st_size, "oid": _oid(p)}
                    for p in files
                ]  # fmt: skip
                self._send(json.dumps(tree).encode(), "application/json")
            elif path.startswith(f"/api/models/{REPO}"):
                self._send(json.dumps({"id": REPO, "sha": commit}).encode(), "application/json")
            elif path.startswith(f"/{REPO}/resolve/"):
                file = source / path.split("/", 5)[5]
                self._send(file.read_bytes(), "application/octet-stream", _oid(file))
            else:
                self.send_error(404)

        do_HEAD = do_GET

        def _send(self, body: bytes, kind: str, etag: str | None = None) -> None:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Repo-Commit", commit)
            if etag:
                self.send_header("ETag", f'"{etag}"')
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield LocalHub(f"http://127.0.0.1:{server.server_port}", cache, commit)
    finally:
        server.shutdown()
        server.server_close()


def _oid(path: Path) -> str:
    """The file's git blob id, the Hub's etag for a file outside LFS."""
    content = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()
