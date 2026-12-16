"""Argparse CLI used by the main ``strands-decider serve-vllm`` typer command and by
``python -m strands_decider.vllm``. The typer command in ``strands_decider.cli`` is the
primary user entry point."""

from __future__ import annotations

import argparse
import os

_LOOPBACK = {
    "VLLM_HOST_IP": "127.0.0.1",
    "GLOO_SOCKET_IFNAME": "lo",
    "NCCL_SOCKET_IFNAME": "lo",
}


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="strands-decider.vllm")
    serve = root.add_subparsers(dest="command", required=True).add_parser("serve")
    serve.add_argument("model", help="checkpoint directory or Hub repo id")
    serve.add_argument("--revision")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--served-model-name", default="strands-decider")
    serve.add_argument("--max-length", type=int)
    serve.add_argument("--max-num-batched-tokens", type=int)
    serve.add_argument("--max-num-seqs", type=int)
    serve.add_argument(
        "--max-images",
        type=int,
        default=4,
        help="images per request (ignored if the checkpoint takes text only)",
    )
    serve.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    serve.add_argument("--tensor-parallel-size", type=int, default=1)
    serve.add_argument("--data-parallel-size", type=int, default=1)
    serve.add_argument("--limit-concurrency", type=int, default=128)
    return root


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    # Opt into the vLLM plugin before `.server` (and vLLM) are imported; the var is
    # inherited by every worker subprocess vLLM spawns.
    os.environ["STRANDS_DECIDER_VLLM_PLUGIN"] = "1"
    for key, value in _LOOPBACK.items():
        os.environ.setdefault(key, value)
    from .server import serve

    serve(args)
