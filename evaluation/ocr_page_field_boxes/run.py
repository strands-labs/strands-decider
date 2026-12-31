"""Run examples/ocr_page_field_boxes on the evaluation rows and score what comes back.

    strands-decider serve StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611 \
        --revision 099eb33e6c4ac0dafc967f73c0042a0cf3e78758 --port 8099
    python -m evaluation.ocr_page_field_boxes.run --data data --out results/26B-A4B

Each field is one call of the example's `find_fields`, unchanged. The field is described as
`the value filled in for "<label>"`, the page is the page file `data.py` wrote, and the page
image goes with it unless `--no-image` is given. `find_fields` runs with `present=0`, so a box
comes back for every field, and the cutoff is applied when the records are scored
(`metrics.py`): the example's own `PRESENT`, and the cutoff with the best score on the `dev`
rows.

Writes <out>/records.jsonl, one record per field, and <out>/summary.json. A record keeps the
`noul` score, the returned box, its IoU with the accepted boxes, the IoU of the OCR line the
first request picked, the two `choice` scores, and the tokens and time of each request. It
keeps no text of the page. A run that stops can be started again: a field already answered is
not asked twice, and a field whose request failed is asked again.

Requests go to a server one at a time, so `latency_ms` is the server's time for a request
with nothing else in flight. `--url` takes several servers of the same model, separated by
commas, and the fields are shared among them.
"""

from __future__ import annotations

import argparse
import base64
import functools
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

from examples.ocr_page_field_boxes import find_fields as ff

from . import metrics

SETS = ("extractbench", "funsd")


class Client(ff.HttpDecider):
    """The example's client. It also keeps how long each request took, measured from here."""

    def __init__(self, url: str | None = None, timeout: float = 900.0) -> None:
        super().__init__(url, timeout)
        self.wall_ms: list[float] = []

    def ask(
        self, state: str, questions: Mapping[str, dict[str, Any]], image: str | None = None
    ) -> Mapping[str, dict[str, Any]]:
        start = time.perf_counter()
        answers = super().ask(state, questions, image)
        self.wall_ms.append(1000 * (time.perf_counter() - start))
        return answers


def health(url: str) -> dict[str, Any] | None:
    """What the server says about itself, or None when it does not answer."""
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=30) as response:
            payload: dict[str, Any] = json.loads(response.read())
    except (OSError, ValueError):
        return None
    return payload


def chosen_line(lines: Sequence[ff.Line], found: ff.Found) -> ff.Line:
    """The OCR line the first request picked for a field that came back with a box.

    Of the lines that read `found.line_text`, it is the one the returned box lies on.
    """
    assert found.box is not None
    box = found.box

    def shared(line: ff.Line) -> float:
        width = min(box[2], line.box[2]) - max(box[0], line.box[0])
        height = min(box[3], line.box[3]) - max(box[1], line.box[1])
        return max(width, 0.0) * max(height, 0.0)

    return max((line for line in lines if line.text == found.line_text), key=shared)


@functools.lru_cache(maxsize=16)
def page_of(page: Path, image: Path) -> tuple[list[ff.Line], str]:
    """The OCR lines of a page file, and the page image file in base64."""
    lines = ff.read_page(json.loads(page.read_text()))
    return lines, base64.b64encode(image.read_bytes()).decode()


def ask_field(
    client: Client, row: Mapping[str, Any], lines: Sequence[ff.Line], image: str | None
) -> dict[str, Any]:
    """Ask the example for one field, and return what a record keeps of the answer."""
    found = ff.find_fields(client, lines, {"field": row["field"]}, image, present=0.0)["field"]
    line_box = None if found.box is None else chosen_line(lines, found).box
    requests = []
    for (body, payload), wall in zip(client.exchanges, client.wall_ms, strict=True):
        part = any(key.endswith(":part") for key in body["questions"])
        requests.append(
            {
                "kind": "part" if part else "line",
                "input_tokens": payload["usage"]["input_tokens"],
                "latency_ms": payload["latency_ms"],
                "wall_ms": round(wall, 1),
            }
        )
    return {
        "present": found.present,
        "box": None if found.box is None else list(found.box),
        "iou": round(metrics.best_iou(found.box, row["boxes"]), 4),
        "line_iou": round(metrics.best_iou(line_box, row["boxes"]), 4),
        "narrowed": found.box is not None and found.text != found.line_text,
        "line_score": found.line_score,
        "part_score": found.part_score,
        "requests": requests,
    }


def load(path: Path) -> dict[str, dict[str, Any]]:
    """The records in `path`, by row. A later record of a row replaces an earlier one."""
    records: dict[str, dict[str, Any]] = {}
    if path.exists():
        with path.open() as file:
            for record in map(json.loads, file):
                records[record["id"]] = record
    return records


def score(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Each set's `dev` and `test` scores at the example's cutoff, and at the cutoff from `dev`."""
    scores: dict[str, Any] = {}
    for name in SETS:
        dev = [r for r in records if r["set"] == name and r["part"] == "dev"]
        test = [r for r in records if r["set"] == name and r["part"] == "test"]
        block: dict[str, Any] = {}
        if dev:
            block["dev"] = metrics.summarise(dev, ff.PRESENT)
            block["dev_cutoff"] = metrics.best_cutoff(dev)
        if test:
            block["test"] = metrics.summarise(test, ff.PRESENT)
        if dev and test:
            block["test_at_dev_cutoff"] = metrics.summarise(test, block["dev_cutoff"])
        if block:
            scores[name] = block
    return scores


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--data", type=Path, required=True, help="the folder data.py built")
    parser.add_argument("--out", type=Path, required=True, help="this run's folder")
    parser.add_argument("--url", default="http://127.0.0.1:8099", help="one server, or several")
    parser.add_argument("--parts", default="dev,test")
    parser.add_argument("--no-image", action="store_true", help="send the OCR lines alone")
    parser.add_argument("--limit", type=int, default=0, help="ask this many fields, spread evenly")
    parser.add_argument("--revision", help="the model revision the servers run, to record")
    parser.add_argument("--hardware", help="the GPU each server runs on, to record")
    args = parser.parse_args(argv)

    urls = args.url.split(",")
    servers = [health(url) for url in urls]
    if None in servers:
        url = urls[servers.index(None)]
        raise SystemExit(f"no server at {url}. Start one with:\n    {ff.SERVE}")
    if len({json.dumps(server, sort_keys=True) for server in servers}) > 1:
        raise SystemExit(f"the servers at {args.url} are not set up alike: {servers}")
    parts = args.parts.split(",")
    with (args.data / "rows.jsonl").open() as file:
        rows = [row for row in map(json.loads, file) if row["part"] in parts]
    rows.sort(key=lambda row: (row["set"], row["page"], row["id"]))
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
    print(f"[run] {len(rows)} fields, {len(rows) - total} already answered", flush=True)

    with path.open("a") as file:

        def work(url: str) -> None:
            """Ask one server for fields, one at a time, until none is left."""
            while True:
                try:
                    row = todo.get_nowait()
                except queue.Empty:
                    return
                lines, image = page_of(args.data / row["page"], args.data / row["image"])
                record = {key: row[key] for key in ("id", "set", "part", "group", "lines")}
                record["candidate_iou"] = row["candidate_iou"]
                try:
                    sent = None if args.no_image else image
                    record.update(ask_field(Client(url), row, lines, sent))
                except (Exception, SystemExit) as failure:  # a failed field is counted wrong
                    if health(url) is None:
                        raise SystemExit(f"the server at {url} stopped answering") from failure
                    record["error"] = f"{type(failure).__name__}: {failure}"[:400]
                with lock:
                    file.write(json.dumps(record) + "\n")
                    file.flush()
                    written = next(count)
                    if written % 50 == 0 or written == total:
                        rate = written / max(time.time() - start, 1e-6)
                        print(f"[run] {written}/{total} fields, {rate:.2f} a second", flush=True)

        with ThreadPoolExecutor(len(urls)) as pool:
            for finished in [pool.submit(work, url) for url in urls]:
                finished.result()

    records = list(load(path).values())
    summary = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "fields": {"asked": len(rows), "answered": sum("error" not in r for r in records)},
        "servers": servers,
        "data": json.loads((args.data / "summary.json").read_text())["versions"],
        "versions": {"python": platform.python_version(), "machine": platform.machine()},
        "scorer": metrics.VERSION,
        "cutoff": ff.PRESENT,
        "scores": score(records),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["scores"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
