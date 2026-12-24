"""Extract exact text spans from a document with `noul` and `choice`.

**Experimental.** A sample of what the existing question types can do, written to be read
rather than deployed. The thresholds and wording are illustrative.

The model never writes text here. It only picks among candidates this module builds from the
document, so every value it returns is a substring of the source, with the offsets to find
it. Three requests per document, each one batch of questions over one state:

1. `noul`: is each field in the document at all?
2. `choice`: which line holds each present field?
3. `choice`: which candidate substring of that line is exactly the value? This request reads
   only the chosen lines and their neighbors, every chosen line in one state.

The three-request design comes from @pauldebanshu19 in #196.

Candidate rules (deterministic, and bounded by the server's option limit):

- **Lines.** The document split on newlines and then at sentence ends, each trimmed of
  surrounding whitespace, blank lines dropped. A document with more lines than the limit is
  ranked in rounds: each round picks a winner from groups of at most `MAX_OPTIONS` lines,
  until one line is left.
- **Substrings.** The whole line, its clause pieces, and every run of up to `MAX_NGRAM` words
  that neither starts nor ends with a stopword, each with its edge punctuation trimmed. A line
  with more candidates than the limit is asked in groups of at most `MAX_OPTIONS`, and the top
  two of each group go to a final round, so no candidate is left out.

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
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Protocol

MAX_OPTIONS = 255
"""The most options one `choice` accepts (`strands_decider.schema.MAX_CHOICE_OPTIONS`)."""

PRESENT = 0.5
"""A `noul` score at or above this counts as present. The policy knob: tune it on your data."""

MAX_NGRAM = 12
"""The longest run of words offered, besides the whole line and its clause pieces.

A larger value offers longer answers and more options per line, so more lines pass
`MAX_OPTIONS` options. Such a line is asked in groups of at most `MAX_OPTIONS`, and the top
two of each group go to a final round.
"""

STOPWORDS = frozenset(
    "a an the of to and or in on at by for with from as is are was were be been being that this "
    "these those which who whom whose its it their his her our your shall will may".split()
)
"""No run of words starts or ends with one of these."""

ABBREVIATIONS = frozenset("mr mrs ms dr st no nos inc ltd co corp jr sr vs etc e.g i.e u.s".split())
"""A line is not cut after one of these, or after a single letter such as an initial.

Each is compared lowercase and without its trailing period, so `No. 4471` stays one line.
"""

EXCERPT = (
    "Document excerpt (the marked line is between >>> and <<<):\n{prev}\n>>> {line} <<<\n{next}"
)
"""The state of the substring request: the chosen line with the line before and after it."""

EXCERPTS = "Document excerpts (in each, the marked line is between >>> and <<<):\n\n{body}"
"""The state when the fields chose several lines: each line's `EXCERPT`, numbered in order."""

_EDGE = " \t\r\n.,;:!?\"'()[]{}<>*-\u2013\u2014"  # trimmed from a candidate's ends
_OPEN, _CLOSE = "([{<", ")]}>"
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+(?=[\"'(\[]?[A-Z0-9])")
_CLAUSE_END = re.compile(r"[;:,]\s")


@dataclass(frozen=True)
class Line:
    number: int  # 1-based position among the lines, after the split at sentence ends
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
    span: Span | None  # None when the field is absent, or its line has no candidate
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
    """The document split at `\\n`, then at sentence ends inside each line.

    A sentence end right after a word in `ABBREVIATIONS` or a single letter is not cut.
    """
    lines: list[Line] = []
    offset = 0
    for raw in document.split("\n"):
        cuts = [0]
        for m in _SENTENCE_END.finditer(raw):
            word = raw[: m.start()].rsplit(maxsplit=1)[-1].lower().removesuffix(".")
            if word not in ABBREVIATIONS and not (len(word) == 1 and word.isalpha()):
                cuts.append(m.end())
        cuts.append(len(raw))
        for a, b in pairwise(cuts):
            stripped = raw[a:b].strip()
            if stripped:
                start = offset + a + raw[a:b].index(stripped)
                lines.append(Line(len(lines) + 1, start, start + len(stripped), stripped))
        offset += len(raw) + 1
    return lines


def _trim(document: str, start: int, end: int) -> tuple[int, int]:
    """Edge punctuation off a span, except a bracket whose pair is inside the span, or a sign.

    `(212) 555-0100` stays whole, and `Agreement).` loses its unpaired `)` and the `.`. A
    leading hyphen or en dash stays before a digit or a currency sign, so `-$120.00` keeps its
    sign and `- Widget` does not.
    """

    def paired_open(i: int) -> bool:
        return document[i] in _OPEN and _CLOSE[_OPEN.index(document[i])] in document[i + 1 : end]

    def paired_close(i: int) -> bool:
        return document[i] in _CLOSE and _OPEN[_CLOSE.index(document[i])] in document[start:i]

    def sign(i: int) -> bool:
        if document[i] not in "-\u2013" or i + 1 == end:
            return False
        return document[i + 1].isdigit() or unicodedata.category(document[i + 1]) == "Sc"

    while start < end and document[start] in _EDGE and not (paired_open(start) or sign(start)):
        start += 1
    while end > start and document[end - 1] in _EDGE and not paired_close(end - 1):
        end -= 1
    return start, end


def _trailing_group_start(document: str, start: int, end: int) -> int | None:
    """Where a span's closing bracketed group opens, or None.

    `UnionBanCal Corporation (the "Company")` gives the offset of its `(`. A span that does not
    end with a group, or that is nothing but the group, gives None.
    """
    if end - start < 2 or document[end - 1] not in _CLOSE:
        return None
    close = document[end - 1]
    opening, depth = _OPEN[_CLOSE.index(close)], 0
    for i in range(end - 1, start - 1, -1):
        if document[i] == close:
            depth += 1
        elif document[i] == opening:
            depth -= 1
            if depth == 0:
                return i if i > start else None
    return None


def _wraps_whole(document: str, start: int, end: int) -> bool:
    """True when the span is one bracketed group from end to end, such as `(ESA)`."""
    if (
        end - start < 3
        or document[start] not in _OPEN
        or document[end - 1] != _CLOSE[_OPEN.index(document[start])]
    ):
        return False
    depth = 0
    for i in range(start, end):
        if document[i] == document[start]:
            depth += 1
        elif document[i] == document[end - 1]:
            depth -= 1
            if depth == 0 and i < end - 1:
                return False
    return depth == 0


def _bare(document: str, word: tuple[int, int]) -> str:
    return document[word[0] : word[1]].strip(_EDGE).lower()


def span_candidates(document: str, line: Line) -> list[Span]:
    """The whole line, its clause pieces and its runs of up to `MAX_NGRAM` words, each trimmed.

    A clause piece runs between `,`, `;` or `:` and has three words or more. A run of words
    neither starts nor ends with a stopword. A span that ends with a bracketed group is offered
    without the group as well, and a span that is one bracketed group by its inside as well.
    Each span is offered once, in the order found.
    """
    candidates: list[Span] = []
    seen: set[tuple[int, int]] = set()

    def offer(start: int, end: int) -> None:
        if end > start and (start, end) not in seen:
            seen.add((start, end))
            candidates.append(Span(start, end, document[start:end]))

    def add(start: int, end: int) -> None:
        start, end = _trim(document, start, end)
        if end <= start:
            return
        offer(start, end)
        group = _trailing_group_start(document, start, end)
        if group is not None:
            offer(*_trim(document, start, group))
        if _wraps_whole(document, start, end):
            offer(*_trim(document, start + 1, end - 1))

    text = document[line.start : line.end]
    add(line.start, line.end)
    cuts = [line.start, *(line.start + m.end() for m in _CLAUSE_END.finditer(text)), line.end]
    for start, end in pairwise(cuts):
        if len(document[start:end].split()) >= 3:
            add(start, end)
    ws = [(line.start + m.start(), line.start + m.end()) for m in re.finditer(r"\S+", text)]
    for first in range(len(ws)):
        if _bare(document, ws[first]) in STOPWORDS:
            continue
        for last in range(first, min(first + MAX_NGRAM, len(ws))):
            if _bare(document, ws[last]) not in STOPWORDS:
                add(ws[first][0], ws[last][1])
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


def excerpt(lines: Sequence[Line], index: int) -> str:
    """What the substring request reads: `lines[index]` marked, with its neighbors."""
    before = lines[index - 1].text if index > 0 else ""
    after = lines[index + 1].text if index + 1 < len(lines) else ""
    return EXCERPT.format(prev=before, line=lines[index].text, next=after)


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
        "criteria": {f"o{i}": s.text for i, s in enumerate(spans)},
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


def _top_two(answer: Mapping[str, Any], group: Sequence[int]) -> list[int]:
    """The two candidates of `group` with the highest scores, ties to the earliest offered."""
    probabilities = answer["probabilities"]
    order = sorted(range(len(group)), key=lambda j: probabilities[f"o{j}"], reverse=True)
    return [group[j] for j in order[:2]]


def _best(answer: Mapping[str, Any], group: Sequence[int]) -> tuple[int, float]:
    """The best candidate of `group` and its score, ties to the candidate built first."""
    probabilities = answer["probabilities"]
    j = max(range(len(group)), key=lambda j: (probabilities[f"o{j}"], -group[j]))
    return group[j], probabilities[f"o{j}"]


def _choose_spans(
    decider: Decider,
    document: str,
    fields: Mapping[str, str],
    lines: Sequence[Line],
    chosen: Mapping[str, Line],
) -> dict[str, tuple[Span | None, float | None]]:
    """Pick each field's candidate, reading every chosen line and its neighbors in one state."""
    candidates = {name: span_candidates(document, chosen[name]) for name in fields}
    picked: dict[str, tuple[Span | None, float | None]] = {}
    asking: list[str] = []
    for name, spans in candidates.items():
        if len(spans) > 1:
            asking.append(name)
        else:
            picked[name] = (spans[0] if spans else None, None)
    numbers = sorted({chosen[name].number for name in asking})
    if len(numbers) == 1:
        state = excerpt(lines, numbers[0] - 1)
    else:
        body = (f"Excerpt {k}:\n{excerpt(lines, n - 1)}" for k, n in enumerate(numbers, 1))
        state = EXCERPTS.format(body="\n\n".join(body))
    pools = {name: list(range(len(candidates[name]))) for name in asking}
    while pools:
        asked = {name: groups(pool) for name, pool in pools.items()}
        questions = {
            f"{name}:span:{g}": span_question(
                fields[name], chosen[name], [candidates[name][i] for i in group]
            )
            for name, grouped in asked.items()
            for g, group in enumerate(grouped)
        }
        answers = decider.ask(state, questions)
        pools = {}
        for name, grouped in asked.items():
            if len(grouped) == 1:
                best, score = _best(answers[f"{name}:span:0"], grouped[0])
                picked[name] = (candidates[name][best], score)
            else:
                pools[name] = [
                    i
                    for g, group in enumerate(grouped)
                    for i in _top_two(answers[f"{name}:span:{g}"], group)
                ]
    return picked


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
    picked = _choose_spans(
        decider, document, found, lines, {name: line for name, (line, _) in chosen.items()}
    )

    results = {}
    for name in fields:
        if name not in found:
            results[name] = FieldResult(name, presence[name], None)
            continue
        span, span_score = picked[name]
        results[name] = FieldResult(name, presence[name], span, chosen[name][1], span_score)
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
        except urllib.error.HTTPError as exc:
            raise SystemExit(f"{self.url} answered {exc.code}: {exc.read().decode()}") from exc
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
