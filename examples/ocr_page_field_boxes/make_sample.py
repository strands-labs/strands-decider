"""Draw the sample page of this example and write its page file.

    python examples/ocr_page_field_boxes/make_sample.py [OUT_DIR]

Writes `sample_page.png`, a synthetic invoice of 850 x 1100 pixels, and `sample_page.json`, its
lines and words with their boxes in the shape `find_fields.py` reads. No OCR engine runs. Every
box comes from the metrics of Pillow's built-in font as the text is drawn. Without OUT_DIR the
two files in this folder are written again. They were made with Pillow 13.0.0.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 850, 1100
INK, RULE, PAPER = (28, 32, 40), (150, 156, 168), (255, 255, 255)

RULES = (168, 268, 424, 480, 582, 716)
"""The height of each ruled line across the page, in pixels from the top."""

LINES = [
    (70, 60, 30, "Cascade Supply Co."),
    (640, 58, 34, "INVOICE"),
    (70, 104, 18, "480 Alder Avenue"),
    (70, 128, 18, "Seattle, WA 98104"),
    (70, 196, 18, "Invoice no: INV-20417"),
    (500, 196, 18, "Invoice date: March 4, 2027"),
    (70, 224, 18, "PO number:"),
    (500, 224, 18, "Due date: April 3, 2027"),
    (70, 296, 18, "Bill to"),
    (500, 296, 18, "Ship to"),
    (70, 324, 18, "Harbor Foods LLC"),
    (500, 324, 18, "Harbor Foods Warehouse"),
    (70, 350, 18, "12 Maple Street"),
    (500, 350, 18, "905 Dock Road"),
    (70, 376, 18, "Portland, OR 97214"),
    (500, 376, 18, "Portland, OR 97214"),
    (70, 452, 18, "Description"),
    (470, 452, 18, "Qty"),
    (560, 452, 18, "Unit price"),
    (680, 452, 18, "Amount"),
    (70, 492, 18, "Organic rolled oats, 25 lb bag"),
    (470, 492, 18, "40"),
    (560, 492, 18, "$18.50"),
    (680, 492, 18, "$740.00"),
    (70, 520, 18, "Sea salt, coarse, 10 lb box"),
    (470, 520, 18, "24"),
    (560, 520, 18, "$12.25"),
    (680, 520, 18, "$294.00"),
    (70, 548, 18, "Olive oil, extra virgin, 3 L tin"),
    (470, 548, 18, "12"),
    (560, 548, 18, "$20.50"),
    (680, 548, 18, "$246.00"),
    (560, 606, 18, "Subtotal"),
    (680, 606, 18, "$1,280.00"),
    (560, 634, 18, "Shipping"),
    (680, 634, 18, "$4.50"),
    (560, 664, 20, "Total due"),
    (680, 664, 20, "$1,284.50"),
    (70, 744, 18, "Payment terms: Net 30 by bank transfer"),
    (70, 772, 18, "Bank: First Cascade Bank, account 0042 7781 05"),
    (70, 1020, 16, "Thank you for your business."),
]
"""(x, y, font size, text) of each line as it is drawn. One entry is one OCR line."""


def on_page(box: Sequence[float]) -> list[float]:
    """A box in pixels as fractions of the page, the way the page file writes it."""
    left, top, right, bottom = box
    return [
        round(left / WIDTH, 4),
        round(top / HEIGHT, 4),
        round(right / WIDTH, 4),
        round(bottom / HEIGHT, 4),
    ]


def draw() -> tuple[Image.Image, dict[str, Any]]:
    """The page image and its page file, as a dictionary."""
    image = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    pen = ImageDraw.Draw(image)
    for y in RULES:
        pen.line((70, y, WIDTH - 70, y), fill=RULE, width=1)
    lines = []
    for x, y, size, text in LINES:
        font = ImageFont.load_default(size)
        pen.text((x, y), text, fill=INK, font=font)
        words, cursor = [], 0
        for word in text.split():
            start = text.index(word, cursor)
            cursor = start + len(word)
            left = x + pen.textlength(text[:start], font=font)
            box = on_page(pen.textbbox((left, y), word, font=font))
            words.append({"text": word, "box": box})
        box = on_page(pen.textbbox((x, y), text, font=font))
        lines.append({"text": text, "box": box, "words": words})
    return image, {"width": WIDTH, "height": HEIGHT, "lines": lines}


def page_file(page: dict[str, Any]) -> str:
    """`page` as JSON, with one row for each line and one for its words."""
    rows = ["{", f' "width": {page["width"]},', f' "height": {page["height"]},', ' "lines": [']
    for number, line in enumerate(page["lines"], start=1):
        words = ", ".join(json.dumps(word) for word in line["words"])
        comma = "," if number < len(page["lines"]) else ""
        rows.append(f'  {{"text": {json.dumps(line["text"])}, "box": {json.dumps(line["box"])},')
        rows.append(f'   "words": [{words}]}}{comma}')
    return "\n".join([*rows, " ]", "}"]) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    out = Path(arguments[0]) if arguments else Path(__file__).parent
    out.mkdir(parents=True, exist_ok=True)
    image, page = draw()
    image.save(out / "sample_page.png", optimize=True)
    (out / "sample_page.json").write_text(page_file(page))
    print(f"wrote sample_page.png and sample_page.json to {out}: {len(page['lines'])} lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
