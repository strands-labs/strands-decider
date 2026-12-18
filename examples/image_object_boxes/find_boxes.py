"""Box the objects that phrases describe in an image, with `choice` and `noul`.

**Experimental.** A sample of what the existing question types can do with an image, written to
be read rather than deployed. The wording, the grid and the thresholds are illustrative.

This is zero-shot visual grounding, not object detection. Each phrase gets one box, and nothing
is trained for it: the boxes come from the released weights as they are.

The model never writes a coordinate. It reads the image and, for each phrase, answers five
questions in one request (the look):

- four `choice` questions, one for each side of the box: ymin, xmin, ymax and xmax. The options
  of each are the positions 0, 20, ... 1000, in thousandths of the image's height or width.
- one `noul`: does the image show the object at all? A score under `PRESENT` ends that phrase
  with no box.

The box is read from the four answers. On each axis it is the pair of positions, low side then
high side, with the largest product of probabilities among the pairs that keep low < high. A
phrase whose sides leave no such pair with a product above 0 gets no box.

The four sides are answered independently, so one of them can land on a neighboring object.
An optional second request (the pick, `pick=True` or `--pick`) checks for that. It writes out a
few whole boxes, built from each side's likeliest positions, as the options of one `choice`
and asks which box it is.

Boxes come back as (left, top, right, bottom) in pixels of the image, counted after its EXIF
orientation is applied. Scores are model scores, not calibrated confidence.

    strands-decider serve StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611 --port 8099
    python examples/image_object_boxes/find_boxes.py --show-requests

STRANDS_DECIDER_URL overrides the endpoint (default http://127.0.0.1:8099).
"""

from __future__ import annotations

import argparse
import base64
import io
import itertools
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

from PIL import Image, ImageDraw, ImageOps

SIDES = ("ymin", "xmin", "ymax", "xmax")
"""The sides of a box, in the order the questions name them."""

STEP = 20
"""Distance between the positions offered for a side. 20 gives 51 options: 0, 20, ... 1000."""

POSITIONS = [str(value) for value in range(0, 1001, STEP)]

PRESENT = 0.3
"""A `noul` score at or above this counts as present. The policy knob: tune it on your data."""

PICK_PEAKS = 2
"""The pick builds its boxes from at most this many of each side's likeliest positions,"""
PICK_FLOOR = 0.02
"""each with at least this probability"""
PICK_APART = 2
"""and at least this many positions away from a likelier one already kept."""

SOFT_TOKEN = 48
MAX_SOFT_TOKENS = 280
"""The server gives an image at most 280 soft tokens of 48 x 48 pixels each
(`strands_decider.core.images`)."""

SERVE = "strands-decider serve StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611 --port 8099"

Box = tuple[int, int, int, int]
"""ymin, xmin, ymax, xmax as positions, in thousandths of the image's height or width."""


@dataclass(frozen=True)
class Found:
    phrase: str
    present: float
    box: tuple[float, float, float, float] | None  # left, top, right, bottom; None: no box
    positions: Box | None = None  # the same box as the model chose it
    look_score: float | None = None  # product of the four sides' probabilities for this box
    pick_score: float | None = None  # None when the pick was not asked


class Decider(Protocol):
    def ask(
        self, image: str, questions: Mapping[str, dict[str, Any]]
    ) -> Mapping[str, dict[str, Any]]: ...


# --------------------------------------------------------------------------- the image


def upright(image: Image.Image) -> Image.Image:
    """The image as the server reads a file: turned by its EXIF orientation, transparent areas
    white, RGB. Every box is in this image's pixels."""
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
    return image.convert("RGB")


def server_size(width: int, height: int) -> tuple[int, int]:
    """(W, H) the server resizes an image to: the aspect ratio kept, each side a multiple of
    48 pixels, at most 280 soft tokens (`strands_decider.core.images.resized_size`)."""
    factor = math.sqrt(MAX_SOFT_TOKENS * SOFT_TOKEN * SOFT_TOKEN / (height * width))
    target_height = math.floor(factor * height / SOFT_TOKEN) * SOFT_TOKEN
    target_width = math.floor(factor * width / SOFT_TOKEN) * SOFT_TOKEN
    if target_height == 0:
        target_height = SOFT_TOKEN
        target_width = min(math.floor(width / height) * SOFT_TOKEN, MAX_SOFT_TOKENS * SOFT_TOKEN)
    elif target_width == 0:
        target_width = SOFT_TOKEN
        target_height = min(math.floor(height / width) * SOFT_TOKEN, MAX_SOFT_TOKENS * SOFT_TOKEN)
    return target_width, target_height


def sent_size(width: int, height: int) -> tuple[int, int]:
    """The size an upright image of `width` x `height` goes out at.

    An image the server would only enlarge keeps its own size. A larger one gets a size the
    server keeps as it is. `server_size` alone is not always one: it rounds each side down to a
    multiple of 48 pixels, which changes the aspect ratio, and the new ratio can round to a
    larger size. Asking again until the answer stops changing ends at a size that stays.
    """
    size = server_size(width, height)
    if width <= size[0] and height <= size[1]:
        return width, height
    while (again := server_size(*size)) != size:
        size = again
    return size


def encode(image: Image.Image) -> str:
    """An upright image as the request carries it, in base64.

    An image the server would only enlarge goes out as it is, as a PNG. A larger one is reduced
    to `sent_size` and goes out as a JPEG, so the upload stays small whatever the photo's size
    and the server does not resize it a second time.
    """
    size = sent_size(*image.size)
    buffer = io.BytesIO()
    if size == image.size:
        image.save(buffer, format="PNG")
    else:
        bicubic = Image.Resampling.BICUBIC
        # Width first, then height: the server's own order (`resize_image`).
        small = image.resize((size[0], image.height), bicubic).resize(size, bicubic)
        # Color at full resolution (4:4:4), so sharp colored edges are not smeared.
        small.save(buffer, format="JPEG", quality=92, subsampling=0)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def to_pixels(box: Box, width: int, height: int) -> tuple[float, float, float, float]:
    ymin, xmin, ymax, xmax = box
    return (
        round(xmin / 1000 * width, 1),
        round(ymin / 1000 * height, 1),
        round(xmax / 1000 * width, 1),
        round(ymax / 1000 * height, 1),
    )


# --------------------------------------------------------------------------- questions


def describe(phrase: str) -> str:
    """The object, in the words every question about it shares.

    The phrase is in double quotes, as a JSON string: a quote or a backslash inside it is escaped.
    """
    quoted = json.dumps(" ".join(phrase.split()), ensure_ascii=False)
    return f"the object this phrase describes: {quoted}"


def box_sentence(phrase: str) -> str:
    return (
        f"The bounding box of {describe(phrase)} is [ymin, xmin, ymax, xmax], with coordinates "
        "normalized to 0-1000: 0 is the top or left border of the image and 1000 the bottom or "
        "right border."
    )


def side_question(phrase: str, side: str) -> dict[str, Any]:
    return {
        "type": "choice",
        "instructions": f"{box_sentence(phrase)} Which value is closest to {side}?",
        "criteria": dict.fromkeys(POSITIONS),
    }


def presence_question(phrase: str) -> dict[str, Any]:
    return {"type": "noul", "instructions": f"The image shows {describe(phrase)}."}


def option_name(box: Box) -> str:
    return f"[{', '.join(str(value) for value in box)}]"


def pick_question(phrase: str, boxes: Sequence[Box]) -> dict[str, Any]:
    return {
        "type": "choice",
        "instructions": f"{box_sentence(phrase)} Which box is it?",
        "criteria": dict.fromkeys(option_name(box) for box in boxes),
    }


# --------------------------------------------------------------------------- reading the look


def best_pair(low: Sequence[float], high: Sequence[float]) -> tuple[int, int] | None:
    """Indices (i, j) with i < j and the largest low[i] * high[j]. Ties go to the earliest.

    None when every such product is 0: the low side is not under the high side anywhere.
    """
    pairs = ((i, j) for i in range(len(low)) for j in range(i + 1, len(high)))
    i, j = max(pairs, key=lambda pair: low[pair[0]] * high[pair[1]])
    return (i, j) if low[i] * high[j] > 0 else None


def own_box(sides: Mapping[str, Sequence[float]]) -> Box | None:
    """The box the look gives on its own, or None when its sides leave no box. `sides` maps each
    side to its probabilities, one per position."""
    rows = best_pair(sides["ymin"], sides["ymax"])
    columns = best_pair(sides["xmin"], sides["xmax"])
    if rows is None or columns is None:
        return None
    return rows[0] * STEP, columns[0] * STEP, rows[1] * STEP, columns[1] * STEP


def peaks(p: Sequence[float]) -> list[int]:
    """The positions the pick tries for one side, as indices: its local maxima, likeliest first,
    each at least `PICK_FLOOR` and `PICK_APART` positions from the ones already kept, at most
    `PICK_PEAKS`. With none over the floor, the likeliest position alone. Of neighbors with the
    same probability the earliest is the maximum, as in `best_pair`."""
    last = len(p) - 1
    local = [
        i for i in range(len(p)) if (i == 0 or p[i] > p[i - 1]) and (i == last or p[i] >= p[i + 1])
    ]
    kept: list[int] = []
    for i in sorted(local, key=lambda i: -p[i]):
        far_enough = all(abs(i - k) >= PICK_APART for k in kept)
        if len(kept) < PICK_PEAKS and p[i] >= PICK_FLOOR and far_enough:
            kept.append(i)
    return kept or [max(range(len(p)), key=lambda i: p[i])]


def pick_options(sides: Mapping[str, Sequence[float]], own: Box) -> list[Box]:
    """The boxes the pick chooses among: the look's own box first, then every other box made of
    the sides' peaks, by the product of the four probabilities. 17 at most."""
    per_side = [[(i * STEP, sides[side][i]) for i in peaks(sides[side])] for side in SIDES]
    others = []
    for combination in itertools.product(*per_side):
        ymin, xmin, ymax, xmax = (value for value, _ in combination)
        if ymax > ymin and xmax > xmin and (ymin, xmin, ymax, xmax) != own:
            score = math.prod(probability for _, probability in combination)
            others.append((score, (ymin, xmin, ymax, xmax)))
    others.sort(key=lambda scored: -scored[0])
    return [own, *(box for _, box in others)]


# --------------------------------------------------------------------------- the flow


def find_boxes(
    decider: Decider,
    image: Image.Image,
    phrases: Mapping[str, str],
    pick: bool = False,
    present: float = PRESENT,
) -> dict[str, Found]:
    """Box what each phrase describes in `image`. `phrases` maps a name to its phrase."""
    if not phrases:
        return {}
    image = upright(image)
    encoded = encode(image)

    questions = {}
    for name, phrase in phrases.items():
        for side in SIDES:
            questions[f"{name}:{side}"] = side_question(phrase, side)
        questions[f"{name}:present"] = presence_question(phrase)
    answers = decider.ask(encoded, questions)

    presence = {name: answers[f"{name}:present"]["noul"] for name in phrases}
    looks = {}
    for name in phrases:
        if presence[name] >= present:
            sides = {
                side: [answers[f"{name}:{side}"]["probabilities"][p] for p in POSITIONS]
                for side in SIDES
            }
            own = own_box(sides)
            if own is not None:
                looks[name] = (sides, own)

    options = {name: pick_options(*look) for name, look in looks.items()} if pick else {}
    pick_questions = {
        f"{name}:pick": pick_question(phrases[name], boxes)
        for name, boxes in options.items()
        if len(boxes) > 1
    }
    picks = decider.ask(encoded, pick_questions) if pick_questions else {}

    results = {}
    for name, phrase in phrases.items():
        if name not in looks:
            results[name] = Found(phrase, presence[name], None)
            continue
        sides, box = looks[name]
        pick_score = None
        if f"{name}:pick" in picks:
            probabilities = picks[f"{name}:pick"]["probabilities"]
            scores = [probabilities[option_name(option)] for option in options[name]]
            best = max(range(len(scores)), key=lambda i: scores[i])  # ties go to the earliest
            box, pick_score = options[name][best], scores[best]
        look_score = math.prod(
            sides[side][value // STEP] for side, value in zip(SIDES, box, strict=True)
        )
        pixels = to_pixels(box, *image.size)
        results[name] = Found(phrase, presence[name], pixels, box, round(look_score, 4), pick_score)
    return results


def draw(image: Image.Image, results: Mapping[str, Found]) -> Image.Image:
    """A copy of the upright image with each box and its name drawn on it."""
    canvas = upright(image)
    pen = ImageDraw.Draw(canvas)
    for name, found in results.items():
        if found.box is not None:
            pen.rectangle(found.box, outline="magenta", width=3)
            corner = (found.box[0] + 7, found.box[1] + 5)
            pen.text(
                corner, name, fill="white", font_size=18, stroke_width=3, stroke_fill="magenta"
            )
    return canvas


# --------------------------------------------------------------------------- live server


class HttpDecider:
    """A minimal `urllib` client that keeps every request and raw response it exchanged."""

    def __init__(self, url: str | None = None, timeout: float = 300.0) -> None:
        url = url or os.environ.get("STRANDS_DECIDER_URL", "http://127.0.0.1:8099")
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.exchanges: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def ask(
        self, image: str, questions: Mapping[str, dict[str, Any]]
    ) -> Mapping[str, dict[str, Any]]:
        body = {"state": "", "images": [image], "questions": dict(questions)}
        request = urllib.request.Request(
            f"{self.url}/v1/systemone",
            data=json.dumps(body).encode(),
            headers={"content-type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise SystemExit(f"{self.url} refused the request ({exc.code}): {detail}") from exc
        except urllib.error.URLError as exc:
            raise SystemExit(
                f"no server at {self.url} ({exc}). Start one with:\n    {SERVE}"
            ) from exc
        self.exchanges.append((body, payload))
        answers: Mapping[str, dict[str, Any]] = payload["answers"]
        return answers


SAMPLE = Path(__file__).with_name("sample_desk.png")

SAMPLE_PHRASES = {
    "mug": "the red mug",
    "clock": "the clock on the wall",
    "plant": "the potted plant",
    "laptop": "the laptop",
}


def phrases_argument(text: str) -> dict[str, str]:
    """`--phrases` as a JSON object of name -> phrase, or a parser error."""
    try:
        phrases: Any = json.loads(text)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"not JSON ({exc})") from None
    if not isinstance(phrases, dict) or not all(isinstance(v, str) for v in phrases.values()):
        raise argparse.ArgumentTypeError(f"expected a JSON object of name -> phrase, got {text!r}")
    return phrases


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("image", nargs="?", type=Path, default=SAMPLE)
    parser.add_argument(
        "--phrases",
        type=phrases_argument,
        default=SAMPLE_PHRASES,
        help='JSON object of name -> phrase, e.g. \'{"dog": "the dog on the left"}\'',
    )
    parser.add_argument("--pick", action="store_true", help="ask the second request, the pick")
    parser.add_argument("--show-requests", action="store_true")
    parser.add_argument("--draw", type=Path, metavar="OUT", help="save the image with its boxes")
    args = parser.parse_args(argv)

    with Image.open(args.image) as opened:
        image = upright(opened)
    decider = HttpDecider()
    results = find_boxes(decider, image, args.phrases, pick=args.pick)

    if args.show_requests:
        for number, (request, response) in enumerate(decider.exchanges, start=1):
            # A JPEG in base64 begins with "/9j/". The other form `encode` sends is a PNG.
            sizes = [
                f"<base64 {'JPEG' if data.startswith('/9j/') else 'PNG'}, {len(data):,} characters>"
                for data in request["images"]
            ]
            print(f"--- request {number} ---\n{json.dumps({**request, 'images': sizes}, indent=2)}")
            print(f"--- response {number} ---\n{json.dumps(response, indent=2)}")
    print(json.dumps({name: asdict(found) for name, found in results.items()}, indent=2))
    if args.draw:
        draw(image, results).save(args.draw)
    return 0


if __name__ == "__main__":
    sys.exit(main())
