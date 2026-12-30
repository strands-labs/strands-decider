"""Draw the sample image of this example: a desk scene made of flat shapes.

    python examples/image_object_boxes/make_sample.py [OUT.png]

The drawing is synthetic. It holds no photo and no third-party asset: every shape is drawn here
with Pillow. `BOXES` gives the box of each object, which the tests use as the right answers.
Without OUT.png the `sample_desk.png` in this folder is written again. It was made with Pillow
13.0.0.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw

WIDTH, HEIGHT = 960, 640
SCALE = 4
"""The scene is drawn at four times its size and reduced, so its edges are smooth."""

BOXES = {
    "clock": (120, 60, 260, 200),
    "lamp": (420, 196, 580, 446),
    "plant": (700, 250, 860, 500),
    "books": (90, 470, 330, 560),
    "mug": (410, 472, 536, 580),
}
"""(left, top, right, bottom) of each object, in pixels of the 960 x 640 image."""

DARK = (52, 58, 70)


def draw() -> Image.Image:
    image = Image.new("RGB", (WIDTH * SCALE, HEIGHT * SCALE), (233, 228, 218))
    pen = ImageDraw.Draw(image)

    def at(*box: float) -> list[float]:
        return [value * SCALE for value in box]

    # The wall and the desk.
    pen.rectangle(at(0, 0, WIDTH, 430), fill=(226, 232, 236))
    pen.rectangle(at(0, 430, WIDTH, HEIGHT), fill=(172, 126, 84))
    pen.rectangle(at(0, 430, WIDTH, 444), fill=(150, 106, 68))

    # The clock on the wall.
    pen.ellipse(at(*BOXES["clock"]), fill=(250, 250, 248), outline=DARK, width=8 * SCALE)
    x, y = 190, 130
    for hour in range(12):
        sine, cosine = math.sin(math.radians(30 * hour)), math.cos(math.radians(30 * hour))
        tick = at(x + 52 * sine, y - 52 * cosine, x + 60 * sine, y - 60 * cosine)
        pen.line(tick, fill=DARK, width=3 * SCALE)
    pen.line(at(x, y, x, y - 44), fill=DARK, width=5 * SCALE)
    pen.line(at(x, y, x + 30, y + 14), fill=DARK, width=5 * SCALE)
    pen.ellipse(at(x - 5, y - 5, x + 5, y + 5), fill=(200, 60, 50))

    # A framed picture, which no sample phrase names.
    pen.rectangle(at(640, 70, 850, 220), fill=(94, 74, 58))
    pen.rectangle(at(654, 84, 836, 206), fill=(170, 206, 226))
    pen.polygon(at(654, 206, 720, 130, 770, 180, 800, 150, 836, 206), fill=(96, 148, 108))
    pen.ellipse(at(780, 96, 808, 124), fill=(246, 214, 96))

    # The desk lamp.
    pen.rectangle(at(476, 426, 564, 446), fill=(60, 66, 80))
    pen.line(at(520, 426, 520, 300), fill=(60, 66, 80), width=10 * SCALE)
    pen.polygon(at(420, 300, 580, 300, 548, 196, 452, 196), fill=(242, 190, 62))

    # The potted plant.
    leaves = (
        (700, 290, 790, 380),
        (770, 250, 860, 350),
        (735, 300, 830, 400),
        (716, 330, 790, 410),
        (780, 320, 856, 404),
    )
    for leaf in leaves:
        pen.ellipse(at(*leaf), fill=(64, 140, 84))
    pen.polygon(at(728, 400, 832, 400, 816, 500, 744, 500), fill=(190, 100, 70))
    pen.rectangle(at(720, 392, 840, 412), fill=(170, 84, 58))

    # Two books lying flat.
    pen.rectangle(at(90, 514, 330, 560), fill=(52, 96, 170))
    pen.rectangle(at(100, 522, 320, 552), fill=(240, 238, 230))
    pen.rectangle(at(90, 514, 118, 560), fill=(40, 76, 140))
    pen.rectangle(at(110, 470, 310, 514), fill=(70, 150, 110))
    pen.rectangle(at(120, 478, 300, 506), fill=(240, 238, 230))
    pen.rectangle(at(110, 470, 136, 514), fill=(52, 120, 86))

    # The red mug.
    pen.ellipse(at(486, 502, 536, 562), outline=(196, 52, 46), width=12 * SCALE)
    pen.rounded_rectangle(at(410, 480, 500, 580), radius=10 * SCALE, fill=(206, 58, 50))
    pen.ellipse(at(410, 472, 500, 494), fill=(232, 96, 86))
    pen.ellipse(at(420, 476, 490, 490), fill=(90, 54, 40))

    return image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    out = Path(arguments[0]) if arguments else Path(__file__).with_name("sample_desk.png")
    draw().save(out, optimize=True)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
