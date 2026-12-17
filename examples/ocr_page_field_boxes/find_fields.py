"""Box a field's value on a page from its OCR lines, with `noul` and `choice`.

**Experimental.** A sample of what the existing question types can do, written to be read
rather than deployed. The threshold and the wording are illustrative.

This is OCR candidate selection, not general object detection. The model never writes text or a
coordinate. It picks among the pieces of text an OCR engine already found on the page, so every
box it returns is the box of an OCR line, or the union of the boxes of neighboring words of one
line. Two requests per page, each one batch of questions for every field over the same state,
the page's OCR lines:

1. `noul`: does the page show each field? `choice`: which OCR line is it?
2. `choice`: which part of that line is exactly the value? The whole line is the first option,
   so a line such as "Invoice date: March 4, 2027" can lose its printed label and a line that
   is all value can stay whole.

Candidate rules (deterministic, and bounded by the server's option limit):

- Lines: the OCR lines in reading order, row by row from the top of the page and left to right
  inside a row. A line is on a row when its vertical center is inside the row's first line, or
  that line's center is inside it. A page with more lines than the limit is ranked in rounds.
  Each round picks a winner from groups of at most `MAX_OPTIONS` lines, until one line is left.
- Parts: the whole line, then every run of neighboring words of the line that has a letter or
  a digit, shortest first and left to right, until `MAX_OPTIONS` are offered. On a line of more
  than 22 words the longest runs are the ones left out.

Boxes are `[left, top, right, bottom]` as fractions of the page width and height, in the
fixture and in the result. Scores are model scores, not calibrated confidence. A `choice` score
is the share the model gave that option among the options offered, so it says nothing about
whether the right piece was among them.

    strands-decider serve StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611 --port 8099
    python examples/ocr_page_field_boxes/find_fields.py --show-requests --draw boxes.png

STRANDS_DECIDER_URL overrides the endpoint (default http://127.0.0.1:8099).
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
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

OVERSHOOT = 0.02
"""A box may reach this far past the page edge, as OCR engines return, and is cut to the page."""

SERVE = "strands-decider serve StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611 --port 8099"

Box = tuple[float, float, float, float]
"""Left, top, right, bottom, as fractions of the page width and height."""


@dataclass(frozen=True)
class Piece:
    """A piece of text with its box: an OCR word, a whole OCR line or a run of its words."""

    text: str
    box: Box


@dataclass(frozen=True)
class Line:
    text: str
    box: Box
    words: tuple[Piece, ...] = ()  # in reading order; empty when the OCR gave lines only


@dataclass(frozen=True)
class Found:
    field: str
    present: float
    text: str | None  # None when the page does not show the field
    box: Box | None
    line_text: str | None = None  # the OCR line the value was found in
    line_score: float | None = None  # None when the page has a single line
    part_score: float | None = None  # None when the line has a single part


class Decider(Protocol):
    def ask(
        self, state: str, questions: Mapping[str, dict[str, Any]], image: str | None = None
    ) -> Mapping[str, dict[str, Any]]: ...


# --------------------------------------------------------------------------- the page


def checked(box: Any, where: str) -> Box:
    """`box` as four fractions of the page, or a `ValueError` that says which one is wrong.

    A box that reaches at most `OVERSHOOT` past the page edge is cut to the page.
    """

    def number(value: Any) -> bool:
        return isinstance(value, int | float) and not isinstance(value, bool)

    sized = isinstance(box, Sequence) and not isinstance(box, str) and len(box) == 4
    if not sized or not all(number(v) and math.isfinite(v) for v in box):
        raise ValueError(f"{where}: a box is four numbers [left, top, right, bottom], got {box!r}")
    near_the_page = all(-OVERSHOOT <= v <= 1 + OVERSHOOT for v in box)
    left, top, right, bottom = (min(max(float(v), 0.0), 1.0) for v in box)
    if not (near_the_page and left < right and top < bottom):
        raise ValueError(
            f"{where}: a box is normalized to the page, 0 <= left < right <= 1 and "
            f"0 <= top < bottom <= 1, got {list(box)}"
        )
    return (left, top, right, bottom)


def word_spans(line: Line, where: str = "") -> list[tuple[int, int]]:
    """(start, end) of each word of `line` in the line's text.

    A `ValueError` when a word is not in the text after the words before it, as when an OCR
    engine writes a word one way in its line and another way on its own.
    """
    spans, cursor = [], 0
    for word in line.words:
        start = line.text.find(word.text, cursor)
        if start < 0:
            raise ValueError(f"{where}word {word.text!r} is not in its line {line.text!r}")
        cursor = start + len(word.text)
        spans.append((start, cursor))
    return spans


def reading_order(lines: Sequence[Line]) -> list[Line]:
    """`lines` row by row from the top of the page, and left to right inside a row.

    A line is on a row when its vertical center is inside the row's first line, or that line's
    center is inside it. A label and the value beside it then stay in order when one of them
    has taller glyphs, as "Subtotal" and "$1,280.00" do.
    """

    def center(line: Line) -> float:
        return (line.box[1] + line.box[3]) / 2

    def same_row(first: Line, line: Line) -> bool:
        inside_first = first.box[1] <= center(line) <= first.box[3]
        return inside_first or line.box[1] <= center(first) <= line.box[3]

    rows: list[list[Line]] = []
    for line in sorted(lines, key=lambda line: (center(line), line.box[0])):
        if rows and same_row(rows[-1][0], line):
            rows[-1].append(line)
        else:
            rows.append([line])
    return [line for row in rows for line in sorted(row, key=lambda line: line.box[0])]


def read_page(page: Mapping[str, Any]) -> list[Line]:
    """The OCR lines of `page` in reading order, with every box and every word checked.

    A page that `find_fields` cannot use fails here, before any request goes out.
    """
    lines = []
    for number, raw in enumerate(page["lines"], start=1):
        where = f"line {number} ({raw['text']!r})"
        words = tuple(
            Piece(word["text"], checked(word["box"], f"{where}, word {word['text']!r}"))
            for word in raw.get("words", ())
        )
        if raw["text"].strip():
            line = Line(raw["text"].strip(), checked(raw["box"], where), words)
            word_spans(line, f"line {number}: ")
            lines.append(line)
    return reading_order(lines)


def quoted(text: str) -> str:
    """`text` in double quotes, as a JSON string: a quote or a backslash inside it is escaped."""
    return json.dumps(text, ensure_ascii=False)


def listed(line: Line) -> str:
    """One OCR line as the model reads it: its text and where it is on the page."""
    return f"{quoted(line.text)} at {[round(v * 1000) for v in line.box]}"


def page_state(lines: Sequence[Line]) -> str:
    head = (
        "Text on the page in reading order, each piece with its box [left, top, right, bottom] "
        "on a 0-1000 page scale:\n"
    )
    return head + "\n".join(f"[{n}] {listed(line)}" for n, line in enumerate(lines, start=1))


# --------------------------------------------------------------------------- candidates


def parts(line: Line, limit: int = MAX_OPTIONS) -> list[Piece]:
    """The whole line, then runs of its neighboring words shortest first, at most `limit`.

    A run's text is cut from the line's own text, and its box is the union of its words' boxes.
    """
    spans = word_spans(line)
    candidates = [Piece(line.text, line.box)]
    for length in range(1, len(spans)):
        for first in range(len(spans) - length + 1):
            text = line.text[spans[first][0] : spans[first + length - 1][1]]
            if len(candidates) < limit and any(character.isalnum() for character in text):
                boxes = [word.box for word in line.words[first : first + length]]
                union = (
                    min(box[0] for box in boxes),
                    min(box[1] for box in boxes),
                    max(box[2] for box in boxes),
                    max(box[3] for box in boxes),
                )
                candidates.append(Piece(text, union))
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


def presence_question(field: str) -> dict[str, Any]:
    return {"type": "noul", "instructions": f"The page shows {field}."}


def line_question(field: str, numbered: Sequence[tuple[int, Line]]) -> dict[str, Any]:
    return {
        "type": "choice",
        "instructions": (
            f"Which piece of text on the page is {field}? It is the value written or filled in "
            "on the page, never the printed label, question or heading that names the field."
        ),
        "criteria": {str(number): listed(line) for number, line in numbered},
    }


def part_question(field: str, line: Line, candidates: Sequence[Piece]) -> dict[str, Any]:
    return {
        "type": "choice",
        "instructions": (
            f"Which part of this line is {field}? It is the value written or filled in, never "
            "the printed label that names the field. Pick the part that gives exactly the "
            f"value, no more and no less. The line: {quoted(line.text)}"
        ),
        "criteria": {str(n): piece.text for n, piece in enumerate(candidates, start=1)},
    }


# --------------------------------------------------------------------------- the flow


def find_fields(
    decider: Decider,
    lines: Sequence[Line],
    fields: Mapping[str, str],
    image: str | None = None,
    present: float = PRESENT,
) -> dict[str, Found]:
    """Find each field's value among the OCR `lines` of one page (`read_page`).

    `fields` maps a field name to what it describes, such as "the invoice date". `image` is the
    page image file in base64. It is optional, and goes with every request that picks a line:
    the first request, and each round after it on a page of more than `MAX_OPTIONS` lines.
    """
    if not lines or not fields:
        return {name: Found(name, 0.0, None, None) for name in fields}
    state = page_state(lines)

    # Request 1: is each field on the page, and which line is it. A page of more lines than one
    # `choice` takes needs more rounds, each among the winners of the round before.
    questions = {f"{name}:present": presence_question(fields[name]) for name in fields}
    pools = {name: list(enumerate(lines, start=1)) for name in fields}
    presence: dict[str, float] = {}
    line_scores: dict[str, float | None] = dict.fromkeys(fields)
    while questions or any(len(pool) > 1 for pool in pools.values()):
        asked = {name: groups(pool) for name, pool in pools.items() if len(pool) > 1}
        for name, grouped in asked.items():
            for g, group in enumerate(grouped):
                questions[f"{name}:line:{g}"] = line_question(fields[name], group)
        answers = decider.ask(state, questions, image)
        presence = presence or {name: answers[f"{name}:present"]["noul"] for name in fields}
        for name, grouped in asked.items():
            winners = []
            for g, group in enumerate(grouped):
                options = [str(number) for number, _ in group]
                best, line_scores[name] = pick(answers[f"{name}:line:{g}"], options)
                winners.append(group[best])
            pools[name] = winners if presence[name] >= present else winners[:1]
        questions = {}
    chosen = {name: pool[0][1] for name, pool in pools.items() if presence[name] >= present}

    # Request 2: which part of its line each value is.
    candidates = {name: parts(line) for name, line in chosen.items()}
    part_questions = {
        f"{name}:part": part_question(fields[name], chosen[name], offered)
        for name, offered in candidates.items()
        if len(offered) > 1
    }
    part_answers = decider.ask(state, part_questions) if part_questions else {}

    results = {}
    for name in fields:
        if name not in chosen:
            results[name] = Found(name, presence[name], None, None)
            continue
        best, part_score = 0, None
        if f"{name}:part" in part_answers:
            options = [str(n) for n in range(1, len(candidates[name]) + 1)]
            best, part_score = pick(part_answers[f"{name}:part"], options)
        piece = candidates[name][best]
        left, top, right, bottom = (round(v, 4) for v in piece.box)
        results[name] = Found(
            name,
            presence[name],
            piece.text,
            (left, top, right, bottom),
            chosen[name].text,
            line_scores[name],
            part_score,
        )
    return results


def draw(image: Path, results: Mapping[str, Found], out: Path) -> None:
    """Save the page image with each returned box and its field name drawn on it."""
    from PIL import Image, ImageDraw  # installed with strands-decider; only `--draw` needs it

    with Image.open(image) as opened:
        page = opened.convert("RGB")
    pen = ImageDraw.Draw(page)
    for name, found in results.items():
        if found.box is not None:
            sides = zip(found.box, page.size * 2, strict=True)
            left, top, right, bottom = (fraction * size for fraction, size in sides)
            pen.rectangle((left - 4, top - 4, right + 4, bottom + 4), outline="magenta", width=2)
            # The name goes right of the box, or above its right end where the page ends.
            x = min(right + 10, page.width - pen.textlength(name, font_size=16) - 10)
            y = top - 3 if x == right + 10 else top - 28
            pen.text(
                (x, y), name, fill="magenta", font_size=16, stroke_width=3, stroke_fill="white"
            )
    page.save(out)


# --------------------------------------------------------------------------- live server


class HttpDecider:
    """A minimal `urllib` client that keeps every request and raw response it exchanged."""

    def __init__(self, url: str | None = None, timeout: float = 300.0) -> None:
        url = url or os.environ.get("STRANDS_DECIDER_URL", "http://127.0.0.1:8099")
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.exchanges: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def ask(
        self, state: str, questions: Mapping[str, dict[str, Any]], image: str | None = None
    ) -> Mapping[str, dict[str, Any]]:
        body: dict[str, Any] = {"state": state, "questions": dict(questions)}
        if image is not None:
            body["images"] = [image]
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
                f"no server at {self.url} ({exc}). Start one with:\n    {SERVE}"
            ) from exc
        self.exchanges.append((body, payload))
        answers: Mapping[str, dict[str, Any]] = payload["answers"]
        return answers


SAMPLE = Path(__file__).with_name("sample_page.json")
SAMPLE_IMAGE = Path(__file__).with_name("sample_page.png")

SAMPLE_FIELDS = {
    "invoice_date": "the invoice date",
    "customer": "the name of the customer the invoice is billed to",
    "ship_city": "the city, state and ZIP code the goods are shipped to",
    "total_due": "the total amount due",
    "purchase_order": "the purchase order number",
}


def fields_argument(text: str) -> dict[str, str]:
    """`--fields` as a JSON object of field name -> description, or a parser error."""
    try:
        fields: Any = json.loads(text)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"not JSON ({exc})") from None
    if not isinstance(fields, dict) or not all(isinstance(v, str) for v in fields.values()):
        raise argparse.ArgumentTypeError(
            f"expected a JSON object of field name -> description, got {text!r}"
        )
    return fields


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("page", nargs="?", type=Path, help="the page's OCR lines, as JSON")
    parser.add_argument(
        "--image", type=Path, help="the page image, sent with every request that picks a line"
    )
    parser.add_argument(
        "--fields",
        type=fields_argument,
        default=SAMPLE_FIELDS,
        help='JSON object of field name -> description, e.g. \'{"total": "the total due"}\'',
    )
    parser.add_argument("--show-requests", action="store_true")
    parser.add_argument("--draw", type=Path, help="save the page image with the boxes drawn on it")
    args = parser.parse_args(argv)
    if args.page is None:
        args.page, args.image = SAMPLE, args.image or SAMPLE_IMAGE
    if args.draw and args.image is None:
        parser.error("--draw needs --image, the page to draw on")

    lines = read_page(json.loads(args.page.read_text()))
    image = base64.b64encode(args.image.read_bytes()).decode() if args.image else None
    decider = HttpDecider()
    results = find_fields(decider, lines, args.fields, image)

    if args.show_requests:
        for number, (request, response) in enumerate(decider.exchanges, start=1):
            if "images" in request:
                shortened = f"<base64 image, {len(request['images'][0]):,} characters>"
                request = {**request, "images": [shortened]}
            print(f"--- request {number} ---\n{json.dumps(request, indent=2)}")
            print(f"--- response {number} ---\n{json.dumps(response, indent=2)}")
    print(json.dumps({name: asdict(found) for name, found in results.items()}, indent=2))
    if args.draw:
        draw(args.image, results, args.draw)
    return 0


if __name__ == "__main__":
    sys.exit(main())
