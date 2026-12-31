"""Scores for the OCR page field boxes evaluation, read from the records `run.py` writes.

One record is one field of one page. `run.py` asks the example for a box whatever the `noul`
score says, and the cutoff is applied here: a box comes back when `present` is at or above it.

- A filled field is right when the returned box has an IoU of 0.5 or more with a box the
  dataset accepts for the field.
- A blank field is right when no box comes back.
- The score of a set is 0.75 x the share of filled fields right + 0.25 x the share of blank
  fields right. A cutoff is chosen on `dev` records only, as the one with the highest score.
- A field whose request failed is wrong, filled or blank.
"""

from __future__ import annotations

import random
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

VERSION = 1
"""The version of these scoring rules, kept in every summary. Raise it when a rule changes."""

FILLED_WEIGHT = 0.75
"""The weight of the filled fields in a set's score. The blank fields weigh the rest."""

Box = Sequence[float]
Record = Mapping[str, Any]


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two [left, top, right, bottom] boxes."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    shared = max(width, 0.0) * max(height, 0.0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared
    return shared / union if union > 0 else 0.0


def best_iou(box: Box | None, accepted: Sequence[Box]) -> float:
    """The highest IoU of `box` with an accepted box, and 0 when there is no box."""
    if box is None:
        return 0.0
    return max((iou(box, other) for other in accepted), default=0.0)


def boxed(record: Record, cutoff: float) -> bool:
    """Whether a box comes back for this field at `cutoff`."""
    return "error" not in record and record["box"] is not None and record["present"] >= cutoff


def right(record: Record, cutoff: float, at: float = 0.5, key: str = "iou") -> bool:
    """Whether the field is right at `cutoff`. `key` is the record's IoU to read."""
    if "error" in record:
        return False
    if record["group"] == "blank":
        return not boxed(record, cutoff)
    return boxed(record, cutoff) and record[key] >= at


def shares(
    records: Sequence[Record], cutoff: float, at: float = 0.5, key: str = "iou"
) -> tuple[float, float]:
    """Percent of the filled fields right, and percent of the blank fields right."""
    filled = [right(r, cutoff, at, key) for r in records if r["group"] == "filled"]
    blank = [right(r, cutoff, at, key) for r in records if r["group"] == "blank"]
    return 100 * sum(filled) / max(len(filled), 1), 100 * sum(blank) / max(len(blank), 1)


def score(records: Sequence[Record], cutoff: float) -> float:
    filled, blank = shares(records, cutoff)
    return FILLED_WEIGHT * filled + (1 - FILLED_WEIGHT) * blank


def best_cutoff(records: Sequence[Record]) -> float:
    """The cutoff with the highest score on `records`, and the lowest such cutoff on a tie.

    The candidates are 0 and every `present` score among the records.
    """
    cutoffs = sorted({0.0} | {r["present"] for r in records if "error" not in r})
    return max(cutoffs, key=lambda cutoff: (score(records, cutoff), -cutoff))


def interval(
    records: Sequence[Record], cutoff: float, draws: int = 2000, seed: int = 7
) -> tuple[float, float]:
    """A 95% bootstrap interval of the score. Filled and blank fields are drawn apart."""
    rng = random.Random(seed)
    filled = [right(r, cutoff) for r in records if r["group"] == "filled"]
    blank = [right(r, cutoff) for r in records if r["group"] == "blank"]

    def share(hits: list[bool]) -> float:
        return 100 * sum(rng.choices(hits, k=len(hits))) / len(hits) if hits else 0.0

    scores = sorted(
        FILLED_WEIGHT * share(filled) + (1 - FILLED_WEIGHT) * share(blank) for _ in range(draws)
    )
    return scores[int(0.025 * draws)], scores[int(0.975 * draws) - 1]


def sent(record: Record, cutoff: float) -> list[Mapping[str, Any]]:
    """The requests the example sends for this field at `cutoff`.

    The first request always goes out. The ones after it go out only for a field that counts
    as present.
    """
    requests: list[Mapping[str, Any]] = record["requests"]
    return requests if record["present"] >= cutoff else requests[:1]


def summarise(records: Sequence[Record], cutoff: float) -> dict[str, Any]:
    """The scores of one part of one set at `cutoff`, and what a field cost."""
    answered = [r for r in records if "error" not in r]
    filled = [r for r in records if r["group"] == "filled"]
    value, blank = shares(records, cutoff)
    low, high = interval(records, cutoff)
    out: dict[str, Any] = {
        "fields": len(records),
        "filled": len(filled),
        "blank": len(records) - len(filled),
        "errors": len(records) - len(answered),
        "cutoff": cutoff,
        "value_boxed": round(value, 1),
        "value_boxed_iou75": round(shares(records, cutoff, at=0.75)[0], 1),
        "blank_left_empty": round(blank, 1),
        "score": round(score(records, cutoff), 1),
        "score_interval": [round(low, 1), round(high, 1)],
        # the OCR line the first request picked, scored like the returned box
        "first_request_alone": round(shares(records, cutoff, key="line_iou")[0], 1),
        # how often some candidate, an OCR line or a part of one, reaches IoU 0.5
        "candidate_reaches": round(
            100 * sum(r["candidate_iou"] >= 0.5 for r in filled) / max(len(filled), 1), 1
        ),
    }
    if answered:
        costs = [sent(r, cutoff) for r in answered]
        out.update(
            {
                "requests": round(statistics.mean(len(c) for c in costs), 2),
                "input_tokens": statistics.median(sum(q["input_tokens"] for q in c) for c in costs),
                "server_seconds": round(
                    statistics.median(sum(q["latency_ms"] for q in c) for c in costs) / 1000, 2
                ),
                "wall_seconds": round(
                    statistics.median(sum(q["wall_ms"] for q in c) for c in costs) / 1000, 2
                ),
                "lines": statistics.median(r["lines"] for r in answered),
            }
        )
    return out
