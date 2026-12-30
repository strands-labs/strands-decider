"""Throughput of several `strands-decider serve` copies on one instance, loaded together.

Reads request bodies (one JSON object per line, as POSTed to /v1/systemone, such as the JevBench
public tasks rendered by its typesafe adapter), optionally asks each body's single question under
`--questions` keys, and runs:

  1. a warm pass: every copy answers every request once (so each copy has loaded or compiled the
     buckets these requests use);
  2. a serial pass: one copy at a time, one request in flight (the per-copy latency, comparable to a
     one-request-per-GPU figure);
  3. a loaded pass: all copies at once, `--clients` closed-loop clients per copy. A copy's clients
     take the next request from one shared list, so each copy answers every request exactly
     `--rounds` times, whatever the number of clients.

Prints and writes requests per second over the whole instance and p50/p95 latency per pass.

  python tools/neuron/throughput.py --requests reqs.jsonl --ports 8100,8101 --questions 1 --out t.json
"""

from __future__ import annotations

import argparse
import json
import queue
import statistics
import threading
import time
import urllib.request


def post(url: str, body: bytes, timeout: float) -> float:
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        resp.read()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}")
    return time.perf_counter() - t


def pct(xs: list[float], p: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, round(p * (len(s) - 1)))]


def stats(lat: list[float], wall: float | None = None) -> dict:
    out = {
        "n": len(lat),
        "p50_ms": round(statistics.median(lat) * 1e3, 1),
        "p95_ms": round(pct(lat, 0.95) * 1e3, 1),
        "mean_ms": round(statistics.fmean(lat) * 1e3, 1),
    }
    if wall:
        out["req_per_s"] = round(len(lat) / wall, 2)
        out["wall_s"] = round(wall, 1)
    return out


def bodies(path: str, questions: int) -> list[bytes]:
    out = []
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        b = json.loads(line)
        if questions > 1:
            (q,) = b["questions"].values()
            b = dict(b, questions={f"decision_{i:02d}": q for i in range(questions)})
        out.append(json.dumps(b).encode())
    return out


def schedule(copy: int, n: int, rounds: int) -> queue.SimpleQueue[int]:
    """The request indices that one copy's clients share: each of the `n` exactly `rounds` times.

    Copies start at different requests, so they don't all send the same one at the same time.
    """
    todo: queue.SimpleQueue[int] = queue.SimpleQueue()
    for j in range(rounds * n):
        todo.put((copy * 7919 + j) % n)
    return todo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True)
    ap.add_argument(
        "--ports", required=True, help="comma-separated ports of the copies on 127.0.0.1"
    )
    ap.add_argument("--questions", type=int, default=1)
    ap.add_argument("--clients", type=int, default=1, help="closed-loop clients per copy")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--skip-warm", action="store_true")
    ap.add_argument("--skip-serial", action="store_true")
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    reqs = bodies(args.requests, args.questions)
    urls = [f"http://127.0.0.1:{p}/v1/systemone" for p in args.ports.split(",")]
    res: dict = {
        "copies": len(urls),
        "questions": args.questions,
        "clients_per_copy": args.clients,
        "requests": len(reqs),
    }

    def warm(u: str) -> None:
        for b in reqs:
            post(u, b, args.timeout)

    if not args.skip_warm:
        t = time.time()
        th = [threading.Thread(target=warm, args=(u,)) for u in urls]
        [x.start() for x in th]
        [x.join() for x in th]
        res["warm_s"] = round(time.time() - t, 1)
        print("warm pass", res["warm_s"], "s", flush=True)
    if not args.skip_serial:
        per = {}
        for u in urls:
            per[u] = stats([post(u, b, args.timeout) for b in reqs])
        allx = [v["p50_ms"] for v in per.values()]
        res["serial"] = per
        print("serial per copy p50 ms", allx, flush=True)
    lat: list[float] = []
    lock = threading.Lock()
    errors: list[str] = []

    def client(u: str, todo: queue.SimpleQueue[int]) -> None:
        mine = []
        try:
            while True:
                try:
                    i = todo.get_nowait()
                except queue.Empty:
                    break
                mine.append(post(u, reqs[i], args.timeout))
        except Exception as e:
            errors.append(repr(e))
        with lock:
            lat.extend(mine)

    th = [
        threading.Thread(target=client, args=(u, todo))
        for u, todo in ((u, schedule(i, len(reqs), args.rounds)) for i, u in enumerate(urls))
        for _ in range(args.clients)
    ]
    t = time.perf_counter()
    [x.start() for x in th]
    [x.join() for x in th]
    wall = time.perf_counter() - t
    res["loaded"] = stats(lat, wall)
    res["errors"] = errors[:5]
    print("loaded", json.dumps(res["loaded"]), "errors", len(errors), flush=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
