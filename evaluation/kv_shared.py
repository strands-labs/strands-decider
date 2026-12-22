"""How much faster E2B and E4B answer when their KV-shared layers run only the tokens read, and
whether the answers stay the same.

`latency` times `DecisionEngine.evaluate` on states of several lengths, with one and with three
questions, both ways, alternating which way goes first. `goldens` answers a checkpoint's
golden_vectors.jsonl both ways and compares each with the golden probabilities, as the conformance
check does (`tests/core_conformance.py`), and the two ways with each other.

    python evaluation/kv_shared.py latency StrandsAgents/strands-decider-E2B-gemma4-v2-2611 \
        --device mps --lengths 64,256,1024,4096 --questions 1,3 --reps 7
    python evaluation/kv_shared.py goldens StrandsAgents/strands-decider-E2B-gemma4-v2-2611 \
        --device mps --max-state 8192 --out goldens.json

The other way is the same backend with its reads never taken by the KV-shared layers, so that
every token runs through every layer, as before the skip, and the backend takes the tokens it
reads from the whole last hidden state.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import sys
import time

import numpy as np
import torch

import strands_decider.backends.transformers as backend_module
from strands_decider.backends.transformers_kv_shared import Reads
from strands_decider.core import DecisionConfig, Request, question_probabilities, render
from strands_decider.decision import load_decision_engine
from strands_decider.modeling import checkpoint_dir

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
from core_conformance import agreement, read_golden_vectors


@contextlib.contextmanager
def every_token(tokens: torch.Tensor):
    yield Reads(tokens)  # never taken


PATHS = {"tokens read": backend_module.reading, "every token": every_token}
SECTION = (
    "Section {n}. Refunds and payout disputes. A customer may request a refund within 30 days of "
    "the charge date. Payouts that fail because of an invalid bank account are retried twice, 24 "
    "hours apart, before the account is flagged for manual review. Agents must confirm the "
    "account holder's identity before changing payout details. "
)
TICKET = "\nCustomer message: Help! My payouts have been failing for 3 days."
QUESTIONS = {
    "team": {
        "type": "choice",
        "instructions": "Which team should handle this message?",
        "criteria": {
            "billing": "payments, invoices, payouts",
            "technical": "bugs and outages",
            "sales": "pricing and upgrades",
            "trust": "fraud and identity",
        },
    },
    "urgent": {"type": "noul", "instructions": "Does the customer need an answer today?"},
    "mood": {
        "type": "score",
        "instructions": "How frustrated is the customer?",
        "criteria": ["calm", "annoyed", "angry", "furious"],
    },
}


@contextlib.contextmanager
def path(name: str):
    backend_module.reading = PATHS[name]
    try:
        yield
    finally:
        backend_module.reading = PATHS["tokens read"]


def sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def state_of(tokenizer, n_tokens: int) -> str:
    """A policy document of `n_tokens` tokens, numbered so that no two sections are the same."""
    body, n = "", 1
    while len(tokenizer.encode(body, add_special_tokens=False).ids) < n_tokens:
        body += SECTION.format(n=n)
        n += 1
    return (
        tokenizer.decode(tokenizer.encode(body, add_special_tokens=False).ids[:n_tokens]) + TICKET
    )


def answers(response) -> list[float]:
    out = []
    for a in response.model_dump()["answers"].values():
        out += [a[k] for k in ("noul", "score") if a.get(k) is not None]
        out += list((a.get("probabilities") or {}).values())
    return out


def latency(args: argparse.Namespace) -> list[dict]:
    engine = load_decision_engine(args.checkpoint, device=args.device, dtype=args.dtype)
    print(json.dumps(engine.describe()), flush=True)
    rows = []
    for length in map(int, args.lengths.split(",")):
        state = state_of(engine.tokenizer, length)
        for k in map(int, args.questions.split(",")):
            request = Request.model_validate(
                {"state": state, "questions": dict(list(QUESTIONS.items())[:k])}
            )
            for name in PATHS:
                with path(name):
                    for _ in range(args.warmup):
                        engine.evaluate(request)
            times: dict[str, list[float]] = {name: [] for name in PATHS}
            last = {}
            for rep in range(args.reps):  # alternating which path goes first
                for name in list(PATHS)[:: 1 if rep % 2 == 0 else -1]:
                    with path(name):
                        sync(args.device)
                        started = time.perf_counter()
                        last[name] = engine.evaluate(request)
                        sync(args.device)
                    times[name].append((time.perf_counter() - started) * 1000)
            read, every = (statistics.median(times[name]) for name in PATHS)
            row = {
                "device": args.device,
                "dtype": engine.describe()["dtype"],
                "state_tokens": length,
                "questions": k,
                "input_tokens": last["tokens read"].usage.input_tokens,
                "every_token_ms": round(every, 1),
                "tokens_read_ms": round(read, 1),
                "speedup": round(every / read, 2),
                "max_abs_diff": float(
                    np.abs(np.subtract(*(answers(last[name]) for name in PATHS))).max()
                ),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def goldens(args: argparse.Namespace) -> dict:
    """Both ways' agreement with the golden vectors, and with each other, on every golden request
    whose state is in range."""
    engine = load_decision_engine(args.checkpoint, device=args.device, dtype=args.dtype)
    folder = checkpoint_dir(args.checkpoint)
    config = DecisionConfig.load(folder)
    probabilities: dict[str, dict] = {name: {} for name in PATHS}
    numbers = []
    with open(os.path.join(folder, "golden_vectors.jsonl"), encoding="utf-8") as f:
        for number, line in enumerate(f):
            golden = json.loads(line)
            if not args.min_state <= len(golden["state_ids"]) < args.max_state:
                continue
            rendered = render(
                Request.model_validate(golden["request"]),
                engine.tokenizer,
                max_length=config.max_length_validated,
            )
            questions = [list(q.question_ids) for q in rendered.questions.values()]
            for name in PATHS:
                with path(name):
                    rows = engine.backend.forward(
                        list(rendered.state_ids), questions, rendered.images
                    )
                got = question_probabilities(rows, config, rendered, weight=engine.weight)
                for q, p in got.items():
                    probabilities[name][(number, q)] = [float(x) for x in p]
            numbers.append(number)
            if args.device == "mps":
                torch.mps.empty_cache()  # long states leave large blocks in MPS's cache
    reference = {
        key: p
        for key, p in read_golden_vectors(os.path.join(folder, "golden_vectors.jsonl")).items()
        if key[0] in set(numbers)
    }
    close = [key for key, p in reference.items() if 0.1 <= max(p) <= 0.9]
    report: dict = {"device": args.device, "requests": len(numbers)}
    for name in PATHS:
        report[f"{name} vs goldens"] = vars(agreement(probabilities[name], reference))
        report[f"{name} vs goldens, close calls"] = vars(
            agreement({k: probabilities[name][k] for k in close}, {k: reference[k] for k in close})
        )
    report["tokens read vs every token"] = vars(agreement(*probabilities.values()))
    print(json.dumps(report, indent=1), flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("latency", "goldens"):
        command = commands.add_parser(name)
        command.add_argument("checkpoint")
        command.add_argument("--device", default="mps")
        command.add_argument("--dtype", default=None, help="float32 or bfloat16; the device's own")
        command.add_argument("--out", default=None, help="Write the results as JSON.")
    commands.choices["latency"].add_argument("--lengths", default="64,256,1024,4096")
    commands.choices["latency"].add_argument("--questions", default="1,3")
    commands.choices["latency"].add_argument("--reps", type=int, default=7)
    commands.choices["latency"].add_argument("--warmup", type=int, default=2)
    commands.choices["goldens"].add_argument("--min-state", type=int, default=0)
    commands.choices["goldens"].add_argument("--max-state", type=int, default=1 << 20)
    args = parser.parse_args()
    result = latency(args) if args.command == "latency" else goldens(args)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
