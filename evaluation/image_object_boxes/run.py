"""Run examples/image_object_boxes on the evaluation rows and score what comes back.

    strands-decider serve StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611 \
        --revision 099eb33e6c4ac0dafc967f73c0042a0cf3e78758 --port 8099
    python -m evaluation.image_object_boxes.run --data data --out results/26B-A4B

Each phrase is asked through the example's `find_boxes`, unchanged, one phrase per call. A
phrase that describes an object is asked twice, once with the first request alone and once
with the pick (`pick=True`). A phrase that describes nothing is asked once, for its `noul`
score. `find_boxes` runs with `present=0`, so a box comes back for every phrase, and the
cutoff is applied when the records are scored (`metrics.py`): the example's own `PRESENT`, and
the cutoff with the best balanced accuracy on the `dev` rows.

Writes <out>/records.jsonl, one record per phrase, and <out>/summary.json. A record keeps the
`noul` score, the two boxes with their scores and their IoU with the object's box, and the
tokens and time of each request. It keeps no phrase. A run that stops can be started again: a
phrase already answered is not asked twice, and a phrase whose request failed is asked again.

Requests go to a server one at a time, so `latency_ms` is the server's time for a request
with nothing else in flight. `--url` takes several servers of the same model, separated by
commas, and the phrases are shared among them.
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import queue
import sys
import threading
import time
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image

from examples.image_object_boxes import find_boxes as fb

from . import metrics


class Client(fb.HttpDecider):
    """The example's client. It also keeps how long each request took, measured from here."""

    def __init__(self, url: str | None = None, timeout: float = 900.0) -> None:
        super().__init__(url, timeout)
        self.wall_ms: list[float] = []

    def ask(
        self, image: str, questions: Mapping[str, dict[str, Any]]
    ) -> Mapping[str, dict[str, Any]]:
        start = time.perf_counter()
        answers = super().ask(image, questions)
        self.wall_ms.append(1000 * (time.perf_counter() - start))
        return answers

    def requests(self) -> list[dict[str, Any]]:
        """The tokens and time of each request this client sent."""
        return [
            {
                "input_tokens": payload["usage"]["input_tokens"],
                "latency_ms": payload["latency_ms"],
                "wall_ms": round(wall, 1),
            }
            for (_, payload), wall in zip(self.exchanges, self.wall_ms, strict=True)
        ]


def health(url: str) -> dict[str, Any] | None:
    """What the server says about itself, or None when it does not answer."""
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=30) as response:
            payload: dict[str, Any] = json.loads(response.read())
    except (OSError, ValueError):
        return None
    return payload


def ask_phrase(url: str, row: Mapping[str, Any], image: Image.Image) -> dict[str, Any]:
    """Ask the example about one phrase, and return what a record keeps of the answers."""
    phrases = {"phrase": row["phrase"]}
    client = Client(url)
    look = fb.find_boxes(client, image, phrases, pick=False, present=0.0)["phrase"]
    out: dict[str, Any] = {
        "present": look.present,
        "look_box": None if look.box is None else list(look.box),
        "look_score": look.look_score,
        "requests": {"look": client.requests()},
    }
    if row["group"] == "present":
        client = Client(url)
        pick = fb.find_boxes(client, image, phrases, pick=True, present=0.0)["phrase"]
        out.update(
            {
                "look_iou": round(metrics.iou(look.box, row["box"]), 4),
                "pick_box": None if pick.box is None else list(pick.box),
                "pick_score": pick.pick_score,
                "pick_iou": round(metrics.iou(pick.box, row["box"]), 4),
            }
        )
        out["requests"]["pick"] = client.requests()
    return out


def load(path: Path) -> dict[str, dict[str, Any]]:
    """The records in `path`, by row. A later record of a row replaces an earlier one."""
    records: dict[str, dict[str, Any]] = {}
    if path.exists():
        with path.open() as file:
            for record in map(json.loads, file):
                records[record["id"]] = record
    return records


def score(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The `dev` and `test` scores at the example's cutoff, and at the cutoff from `dev`."""
    dev = [r for r in records if r["part"] == "dev"]
    test = [r for r in records if r["part"] == "test"]
    scores: dict[str, Any] = {}
    if dev:
        scores["dev"] = metrics.summarise(dev, fb.PRESENT)
        scores["dev_cutoff"] = metrics.best_cutoff(dev)
    if test:
        scores["test"] = metrics.summarise(test, fb.PRESENT)
    if dev and test:
        scores["test_at_dev_cutoff"] = metrics.summarise(test, scores["dev_cutoff"])
    return scores


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--data", type=Path, required=True, help="the folder data.py built")
    parser.add_argument("--out", type=Path, required=True, help="this run's folder")
    parser.add_argument("--url", default="http://127.0.0.1:8099", help="one server, or several")
    parser.add_argument("--parts", default="dev,test")
    parser.add_argument("--limit", type=int, default=0, help="ask this many phrases, spread evenly")
    parser.add_argument("--revision", help="the model revision the servers run, to record")
    parser.add_argument("--hardware", help="the GPU each server runs on, to record")
    args = parser.parse_args(argv)

    urls = args.url.split(",")
    servers = [health(url) for url in urls]
    if None in servers:
        url = urls[servers.index(None)]
        raise SystemExit(f"no server at {url}. Start one with:\n    {fb.SERVE}")
    if len({json.dumps(server, sort_keys=True) for server in servers}) > 1:
        raise SystemExit(f"the servers at {args.url} are not set up alike: {servers}")
    parts = args.parts.split(",")
    with (args.data / "rows.jsonl").open() as file:
        rows = [row for row in map(json.loads, file) if row["part"] in parts]
    if args.limit:
        rows = rows[:: max(1, len(rows) // args.limit)][: args.limit]

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "records.jsonl"
    done = {key for key, record in load(path).items() if "error" not in record}
    todo: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()
    for row in rows:
        if row["id"] not in done:
            todo.put(row)
    total, start, lock, count = todo.qsize(), time.time(), threading.Lock(), itertools.count(1)
    print(f"[run] {len(rows)} phrases, {len(rows) - total} already answered", flush=True)

    with path.open("a") as file:

        def work(url: str) -> None:
            """Ask one server about phrases, one at a time, until none is left."""
            while True:
                try:
                    row = todo.get_nowait()
                except queue.Empty:
                    return
                record = {key: row[key] for key in ("id", "part", "group")}
                try:
                    with Image.open(args.data / row["image"]) as opened:
                        image = fb.upright(opened)
                    record.update(ask_phrase(url, row, image))
                except (Exception, SystemExit) as failure:  # a failed phrase is counted wrong
                    if health(url) is None:
                        raise SystemExit(f"the server at {url} stopped answering") from failure
                    record["error"] = f"{type(failure).__name__}: {failure}"[:400]
                with lock:
                    file.write(json.dumps(record) + "\n")
                    file.flush()
                    written = next(count)
                    if written % 50 == 0 or written == total:
                        rate = written / max(time.time() - start, 1e-6)
                        print(f"[run] {written}/{total} phrases, {rate:.2f} a second", flush=True)

        with ThreadPoolExecutor(len(urls)) as pool:
            for finished in [pool.submit(work, url) for url in urls]:
                finished.result()

    records = list(load(path).values())
    summary = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "phrases": {"asked": len(rows), "answered": sum("error" not in r for r in records)},
        "servers": servers,
        "data": json.loads((args.data / "summary.json").read_text())["versions"],
        "versions": {"python": platform.python_version(), "machine": platform.machine()},
        "scorer": metrics.VERSION,
        "cutoff": fb.PRESENT,
        "scores": score(records),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["scores"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
