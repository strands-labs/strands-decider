"""Extract exact text spans from a document with `noul` and `choice`.

**Experimental.** A sample of what the existing question types can do, written to be read
rather than deployed. The thresholds and wording are illustrative.

The model never writes text here. It only picks among candidates this module builds from the
document, so every value it returns is a substring of the source, with the offsets to find
it. Three requests per document, each one batch of questions over the same state:

1. `noul`: is each field in the document at all?
2. `choice`: which line holds each present field?
3. `choice`: which candidate substring of that line is exactly the value?

Candidate rules (deterministic, and bounded by the server's option limit):

- **Lines.** The document split on newlines, each trimmed of surrounding whitespace, blank
  lines dropped. A document with more lines than the limit is ranked in rounds: each round
  picks a winner from groups of at most `MAX_OPTIONS` lines, until one line is left.
- **Substrings.** The line is split into words on whitespace, with leading and trailing
  punctuation trimmed from each word. The candidates are the whole line, then every
  contiguous run of words, shortest first and left to right, until `MAX_OPTIONS` are
  offered. On a line of more than 22 words the longest runs are the ones left out.

The model sees each candidate with its whitespace collapsed to single spaces. The returned
offsets always point into the original document, zero-based and end-exclusive.

Scores are model scores, not calibrated confidence. A `choice` score is the share the model
gave that option among the options offered, so it says nothing about whether the right
answer was among them.

    strands-decider serve StrandsAgents/strands-decider-E2B-gemma4-v2-2611 --port 8099
    python examples/extract_text_with_choices/extract.py --show-requests

STRANDS_DECIDER_URL overrides the endpoint (default http://127.0.0.1:8099).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

MAX_OPTIONS = 255
"""The most options one `choice` accepts (`strands_decider.schema.MAX_CHOICE_OPTIONS`)."""

PRESENT = 0.5
"""A `noul` score at or above this counts as present. The policy knob: tune it on your data."""

_LEADING_PUNCTUATION = "([{\"'"
_TRAILING_PUNCTUATION = ".,;:!?)]}\"'"


@dataclass(frozen=True)
class Line:
    number: int  # 1-based, counting every line of the document, blank ones included
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class FieldResult:
    field: str
    present: float
    span: Span | None  # None when the field is absent
    line_score: float | None = None  # None when there was only one line to pick
    span_score: float | None = None  # None when there was only one candidate to pick


class Decider(Protocol):
    def ask(
        self, state: str, questions: Mapping[str, dict[str, Any]]
    ) -> Mapping[str, dict[str, Any]]: ...


# --------------------------------------------------------------------------- candidates


def normalize(text: str) -> str:
    """Collapse runs of whitespace to one space. Used only for what the model reads."""
    return " ".join(text.split())


def split_lines(document: str) -> list[Line]:
    lines = []
    offset = 0
    for number, raw in enumerate(document.splitlines(keepends=True), start=1):
        body = raw.rstrip("\r\n")
        stripped = body.strip()
        if stripped:
            start = offset + body.index(stripped)
            lines.append(Line(number, start, start + len(stripped), stripped))
        offset += len(raw)
    return lines


def words(line: Line) -> list[Span]:
    """Words of `line` with absolute offsets, punctuation trimmed from their edges."""
    found = []
    for match in re.finditer(r"\S+", line.text):
        token = match.group()
        left = len(token) - len(token.lstrip(_LEADING_PUNCTUATION))
        right = len(token.rstrip(_TRAILING_PUNCTUATION))
        if left < right:
            start = line.start + match.start() + left
            end = line.start + match.start() + right
            found.append(Span(start, end, token[left:right]))
    return found


def span_candidates(document: str, line: Line, limit: int = MAX_OPTIONS) -> list[Span]:
    """The whole line, then contiguous word runs shortest first, at most `limit` in all."""
    candidates = [Span(line.start, line.end, line.text)]
    seen = {(line.start, line.end)}
    ws = words(line)
    for length in range(1, len(ws) + 1):
        for first in range(len(ws) - length + 1):
            start, end = ws[first].start, ws[first + length - 1].end
            if (start, end) in seen:
                continue
            if len(candidates) == limit:
                return candidates
            seen.add((start, end))
            candidates.append(Span(start, end, document[start:end]))
    return candidates


def groups(items: Sequence[Any], limit: int = MAX_OPTIONS) -> list[list[Any]]:
    """Split `items` into the fewest groups of at most `limit`, sizes as even as possible.

    Even sizes keep every group at two or more items, which `choice` requires.
    """
    count = math.ceil(len(items) / limit)
    size, extra = divmod(len(items), count)
    out, start = [], 0
    for index in range(count):
        end = start + size + (1 if index < extra else 0)
        out.append(list(items[start:end]))
        start = end
    return out


def pick(answer: Mapping[str, Any], options: Sequence[str]) -> tuple[int, float]:
    """Index and score of the best option. Ties go to the earliest option offered.

    Read from `probabilities` rather than the server's `choice`, so the tie rule is ours.
    """
    probabilities = answer["probabilities"]
    best = max(range(len(options)), key=lambda i: (probabilities[options[i]], -i))
    return best, probabilities[options[best]]


# --------------------------------------------------------------------------- questions


def presence_question(description: str) -> dict[str, Any]:
    return {
        "type": "noul",
        "instructions": f"Does the document state the {description}?",
        "criteria": {
            "true": f"the document contains the {description} as written text",
            "false": f"the document does not contain the {description}",
        },
    }


def line_question(description: str, lines: Sequence[Line]) -> dict[str, Any]:
    return {
        "type": "choice",
        "instructions": f"Which line of the document contains the {description}?",
        "criteria": {f"line {line.number}": normalize(line.text) for line in lines},
    }


def span_question(description: str, line: Line, spans: Sequence[Span]) -> dict[str, Any]:
    return {
        "type": "choice",
        "instructions": (
            f"Which option is exactly the {description}, with nothing before or after it? "
            f"It appears in this line: {normalize(line.text)}"
        ),
        "criteria": {f"option {i}": normalize(s.text) for i, s in enumerate(spans, start=1)},
    }


# --------------------------------------------------------------------------- the flow


def _choose_lines(
    decider: Decider, document: str, fields: Mapping[str, str], lines: Sequence[Line]
) -> dict[str, tuple[Line, float | None]]:
    pools: dict[str, list[Line]] = {name: list(lines) for name in fields}
    scores: dict[str, float | None] = dict.fromkeys(fields)
    while any(len(pool) > 1 for pool in pools.values()):
        questions: dict[str, dict[str, Any]] = {}
        asked: dict[str, list[list[Line]]] = {}
        for name, pool in pools.items():
            if len(pool) > 1:
                asked[name] = groups(pool)
                for g, group in enumerate(asked[name]):
                    questions[f"{name}:line:{g}"] = line_question(fields[name], group)
        answers = decider.ask(document, questions)
        for name, grouped in asked.items():
            winners = []
            for g, group in enumerate(grouped):
                options = [f"line {line.number}" for line in group]
                best, score = pick(answers[f"{name}:line:{g}"], options)
                winners.append(group[best])
                scores[name] = score
            pools[name] = winners
    return {name: (pool[0], scores[name]) for name, pool in pools.items()}


def extract(
    decider: Decider,
    document: str,
    fields: Mapping[str, str],
    present: float = PRESENT,
) -> dict[str, FieldResult]:
    """Find each field in `document`. `fields` maps a field name to what it describes."""
    lines = split_lines(document)
    if not lines or not fields:
        return {name: FieldResult(name, 0.0, None) for name in fields}

    answers = decider.ask(
        document,
        {f"{name}:present": presence_question(desc) for name, desc in fields.items()},
    )
    presence = {name: answers[f"{name}:present"]["noul"] for name in fields}
    found = {name: desc for name, desc in fields.items() if presence[name] >= present}
    if not found:
        return {name: FieldResult(name, presence[name], None) for name in fields}

    chosen = _choose_lines(decider, document, found, lines)

    candidates = {name: span_candidates(document, chosen[name][0]) for name in found}
    span_questions = {
        f"{name}:span": span_question(found[name], chosen[name][0], spans)
        for name, spans in candidates.items()
        if len(spans) > 1
    }
    span_answers = decider.ask(document, span_questions) if span_questions else {}

    results = {}
    for name in fields:
        if name not in found:
            results[name] = FieldResult(name, presence[name], None)
            continue
        spans = candidates[name]
        if len(spans) > 1:
            options = [f"option {i}" for i in range(1, len(spans) + 1)]
            best, span_score = pick(span_answers[f"{name}:span"], options)
        else:
            best, span_score = 0, None
        results[name] = FieldResult(name, presence[name], spans[best], chosen[name][1], span_score)
    return results


# --------------------------------------------------------------------------- live server


class HttpDecider:
    """A minimal `urllib` client that keeps every request and raw response it exchanged."""

    def __init__(self, url: str | None = None, timeout: float = 120.0) -> None:
        url = url or os.environ.get("STRANDS_DECIDER_URL", "http://127.0.0.1:8099")
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.exchanges: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def ask(
        self, state: str, questions: Mapping[str, dict[str, Any]]
    ) -> Mapping[str, dict[str, Any]]:
        body = {"state": state, "questions": dict(questions)}
        request = urllib.request.Request(
            f"{self.url}/v1/systemone",
            data=json.dumps(body).encode(),
            headers={"content-type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read())
        except urllib.error.URLError as exc:
            raise SystemExit(
                f"no server at {self.url} ({exc}). Start one with:\n"
                "    strands-decider serve StrandsAgents/strands-decider-E2B-gemma4-v2-2611 "
                "--port 8099"
            ) from exc
        self.exchanges.append((body, payload))
        answers: Mapping[str, dict[str, Any]] = payload["answers"]
        return answers


SAMPLE = Path(__file__).with_name("sample_invoice.txt")

SAMPLE_FIELDS = {
    "invoice_number": "invoice number",
    "invoice_date": "invoice date",
    "total_due": "total amount due",
    "payment_terms": "payment terms sentence",
    "purchase_order": "purchase order number",
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("document", nargs="?", type=Path, default=SAMPLE)
    parser.add_argument(
        "--fields",
        type=json.loads,
        default=SAMPLE_FIELDS,
        help='JSON object of field name -> description, e.g. \'{"total": "total due"}\'',
    )
    parser.add_argument("--show-requests", action="store_true")
    args = parser.parse_args(argv)

    document = args.document.read_text()
    decider = HttpDecider()
    results = extract(decider, document, args.fields)

    if args.show_requests:
        for number, (request, response) in enumerate(decider.exchanges, start=1):
            print(f"--- request {number} ---\n{json.dumps(request, indent=2)}")
            print(f"--- response {number} ---\n{json.dumps(response, indent=2)}")
    print(json.dumps({name: asdict(r) for name, r in results.items()}, indent=2))

    for result in results.values():
        if result.span is not None:
            assert document[result.span.start : result.span.end] == result.span.text
    return 0


if __name__ == "__main__":
    sys.exit(main())
