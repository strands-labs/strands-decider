"""Scores for the image object boxes evaluation, read from the records `run.py` writes.

One record is one phrase of one image. `run.py` asks the example for a box whatever the `noul`
score says, and a cutoff on `present` is applied here.

- A phrase that describes an object is right when the returned box has an IoU of 0.5 or more
  with the object's box. Two boxes are scored: the one the first request gives (`look`), and the
  one the second request picks (`pick`).
- A phrase that describes nothing in the image is right when no box comes back.
- The cutoff is scored by its balanced accuracy: the mean of the share of real phrases that
  keep their box and the share of absent phrases that get none. A cutoff is chosen on `dev`
  records only, as the one with the highest balanced accuracy.
- A phrase whose request failed is wrong, real or absent.
"""

from __future__ import annotations

import random
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

VERSION = 1
"""The version of these scoring rules, kept in every summary. Raise it when a rule changes."""

Box = Sequence[float]
Record = Mapping[str, Any]


def iou(a: Box | None, b: Box) -> float:
    """Intersection over union of two [left, top, right, bottom] boxes, and 0 with no box."""
    if a is None:
        return 0.0
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    shared = max(width, 0.0) * max(height, 0.0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared
    return shared / union if union > 0 else 0.0


def boxed(record: Record, cutoff: float) -> bool:
    """Whether a box comes back for this phrase at `cutoff`."""
    answered = "error" not in record and record["look_box"] is not None
    return answered and record["present"] >= cutoff


def hit(record: Record, key: str, cutoff: float = 0.0, at: float = 0.5) -> bool:
    """Whether the `look` or the `pick` box of a real phrase is right at `cutoff`."""
    return boxed(record, cutoff) and record[f"{key}_iou"] >= at


def percent(hits: Sequence[bool]) -> float:
    return 100 * sum(hits) / max(len(hits), 1)


def presence(records: Sequence[Record], cutoff: float) -> tuple[float, float]:
    """Percent of real phrases that keep their box, and of absent phrases that get none."""
    real = [boxed(r, cutoff) for r in records if r["group"] == "present"]
    absent = ["error" not in r and not boxed(r, cutoff) for r in records if r["group"] == "absent"]
    return percent(real), percent(absent)


def balanced_accuracy(records: Sequence[Record], cutoff: float) -> float:
    return sum(presence(records, cutoff)) / 2


def best_cutoff(records: Sequence[Record]) -> float:
    """The cutoff with the highest balanced accuracy on `records`, the lowest one on a tie.

    The candidates are 0 and every `present` score among the records.
    """
    cutoffs = sorted({0.0} | {r["present"] for r in records if "error" not in r})
    return max(cutoffs, key=lambda cutoff: (balanced_accuracy(records, cutoff), -cutoff))


def interval(hits: Sequence[bool], draws: int = 2000, seed: int = 7) -> list[float]:
    """A 95% bootstrap interval of a percentage."""
    if not hits:
        return [0.0, 0.0]
    rng = random.Random(seed)
    means = sorted(percent(rng.choices(hits, k=len(hits))) for _ in range(draws))
    return [round(means[int(0.025 * draws)], 1), round(means[int(0.975 * draws) - 1], 1)]


def summarise(records: Sequence[Record], cutoff: float) -> dict[str, Any]:
    """The scores of one part at `cutoff`, and what a request cost."""
    real = [r for r in records if r["group"] == "present"]
    answered = [r for r in real if "error" not in r]
    box_kept, no_box = presence(records, cutoff)
    out: dict[str, Any] = {
        "phrases": len(real),
        "absent": len(records) - len(real),
        "errors": sum("error" in r for r in records),
        "cutoff": cutoff,
    }
    for key, name in (("look", "one_request"), ("pick", "with_pick")):
        # a box for every phrase, whatever `present` says
        out[name] = round(percent([hit(r, key) for r in real]), 1)
        out[f"{name}_interval"] = interval([hit(r, key) for r in real])
        out[f"{name}_iou75"] = round(percent([hit(r, key, at=0.75) for r in real]), 1)
        # as the example runs: a phrase under the cutoff gets no box, which is a miss
        out[f"{name}_at_cutoff"] = round(percent([hit(r, key, cutoff) for r in real]), 1)
    out.update(
        {
            "box_kept": round(box_kept, 1),
            "no_box_when_absent": round(no_box, 1),
            "balanced_accuracy": round((box_kept + no_box) / 2, 1),
        }
    )
    if answered:
        looks = [r["requests"]["look"][0] for r in answered]
        picks = [r["requests"]["pick"][1] for r in answered if len(r["requests"]["pick"]) > 1]
        changed = [r["pick_box"] != r["look_box"] for r in answered]
        out.update(
            {
                "pick_asked": round(100 * len(picks) / len(answered), 1),
                "pick_changed": round(percent(changed), 1),
                "look_input_tokens": statistics.median(q["input_tokens"] for q in looks),
                "look_server_seconds": round(
                    statistics.median(q["latency_ms"] for q in looks) / 1000, 2
                ),
                "look_wall_seconds": round(
                    statistics.median(q["wall_ms"] for q in looks) / 1000, 2
                ),
            }
        )
        if picks:
            out["pick_input_tokens"] = statistics.median(q["input_tokens"] for q in picks)
            out["pick_server_seconds"] = round(
                statistics.median(q["latency_ms"] for q in picks) / 1000, 2
            )
    return out
