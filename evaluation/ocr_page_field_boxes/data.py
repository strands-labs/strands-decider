"""Build the rows, page images and OCR lines this evaluation asks about.

    pip install -e . pypdfium2==5.15.2 rapidocr-onnxruntime==1.4.4
    python -m evaluation.ocr_page_field_boxes.data --out data

A row is one field of one page. `rows.json` names every row by its public identifier, and this
script rebuilds the rest from the two datasets, each pinned:

- ExtractBench (`llamaindex/ExtractBench`, the short split): a field is a top-level property of
  the document's schema, named by the schema's title for it. It is filled when the expected
  value is not null, and its accepted boxes are the evidence boxes a person verified, on the
  page of the first one. It is blank when the expected value is null. Blank fields come from
  one-page documents only, because a missing value has no page.
- FUNSD: a field is an entity labelled "question", named by its text. It is filled when it
  links to exactly one "answer" entity, whose box is the accepted box. It is blank when it
  links to nothing.

A PDF page is rendered with pypdfium2 at 150 DPI, and a FUNSD page is the dataset's own scan.
RapidOCR reads each page. Its lines become the lines of the example's page file, and its
character boxes are joined into words at letters, digits and single symbols.

Writes <out>/rows.jsonl, <out>/pages/<set>/<page>.json (the example's page file),
<out>/images/<set>/<page>.png and <out>/summary.json: the row counts, how often an OCR
candidate reaches an accepted box, and the versions used. The downloads are parsed, never run.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import sys
import urllib.request
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from examples.ocr_page_field_boxes import find_fields as ff

from .metrics import best_iou

EB_REPO = "llamaindex/ExtractBench"
EB_REV = "cf8568882e56774bc550a58e054d88620176eb27"
EB_CASES = "short.jsonl"
FUNSD_URL = "https://guillaumejaume.github.io/FUNSD/dataset.zip"
FUNSD_SHA256 = "c31735649e4f441bcbb4fd0f379574f7520b42286e80b01d80b445649d54761f"
DPI = 150
ROWS = Path(__file__).with_name("rows.json")
WORD = re.compile(r"[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9]")
LIBRARIES = (
    "rapidocr-onnxruntime",
    "onnxruntime",
    "opencv-python",
    "opencv-python-headless",
    "pypdfium2",
    "pillow",
    "numpy",
)


# --------------------------------------------------------------------------- the fields


def label_of(text: str) -> str:
    """A field's name as it is asked: single spaces, and no colon at the end."""
    return re.sub(r"\s+", " ", text).strip().rstrip(":").strip()


def describe(label: str) -> str:
    """What `find_fields` is asked to find for the field named `label`."""
    return f"the value filled in for {json.dumps(label, ensure_ascii=False)}"


def extractbench_field(
    case: Mapping[str, Any], key: str
) -> tuple[str, str, int, list[list[float]]]:
    """Label, group, page number and accepted boxes of one ExtractBench field.

    The boxes are [left, top, right, bottom] in fractions of the page.
    """
    schema, expected, rules = (
        json.loads(case[name]) for name in ("data_schema", "expected_output", "field_rules")
    )
    label = label_of(str(schema["properties"][key].get("title") or ""))
    if expected[key] is None:
        return label, "blank", 1, []
    rule = rules.get(key) or {}
    evidence = [
        e
        for e in rule.get("evidence") or []
        if e.get("page") and e.get("bbox") and e["bbox"][2] > 0 and e["bbox"][3] > 0
    ]
    if not evidence or not rule.get("verified") or rule.get("verified_by") != "human":
        raise ValueError(f"{case['id']} {key}: no evidence box that a person verified")
    page = evidence[0]["page"]
    boxes = [e["bbox"] for e in evidence if e["page"] == page]
    return label, "filled", page, [[x, y, x + w, y + h] for x, y, w, h in boxes]


def funsd_field(
    form: Sequence[Mapping[str, Any]], entity: int
) -> tuple[str, str, list[list[float]]]:
    """Label, group and accepted boxes of one FUNSD field. The boxes are in pixels."""
    entities = {e["id"]: e for e in form}
    question = entities[entity]
    if question["label"] != "question":
        raise ValueError(f"entity {entity} is not a question")
    label = label_of(question["text"])
    linked = [entities[b] for a, b in question["linking"] if a == entity and b in entities]
    if not linked:
        return label, "blank", []
    if len(linked) == 1 and linked[0]["label"] == "answer" and linked[0]["text"].strip():
        return label, "filled", [[float(v) for v in linked[0]["box"]]]
    raise ValueError(f"entity {entity} links to more than one answer")


# --------------------------------------------------------------------------- the pages


def fit(box: Sequence[float], width: int, height: int) -> list[float]:
    """A pixel box in fractions of the page, kept inside the page and never empty."""
    left, top = max(box[0] / width, 0.0), max(box[1] / height, 0.0)
    right, bottom = min(box[2] / width, 1.0), min(box[3] / height, 1.0)
    if right <= left:
        left, right = max(min(left, 1.0) - 1 / width, 0.0), min(max(left, 0.0) + 1 / width, 1.0)
    if bottom <= top:
        top, bottom = max(min(top, 1.0) - 1 / height, 0.0), min(max(top, 0.0) + 1 / height, 1.0)
    return [round(left, 5), round(top, 5), round(right, 5), round(bottom, 5)]


def page_lines(result: Sequence[Sequence[Any]], width: int, height: int) -> list[dict[str, Any]]:
    """RapidOCR's rows for one page (`return_word_box=True`) as the lines of a page file.

    A row is [four corner points, text, score, one quadrilateral per character, the characters].
    A word is a run of letters, a run of digits or one symbol, and its box is the union of its
    characters' boxes. A line whose characters do not match its text keeps no words.
    """

    def around(points: Sequence[Sequence[float]]) -> list[float]:
        xs, ys = [float(p[0]) for p in points], [float(p[1]) for p in points]
        return [min(xs), min(ys), max(xs), max(ys)]

    lines = []
    for row in result:
        text = row[1]
        if not text.strip():
            continue
        words = []
        if len(row) >= 5 and len(row[3]) == len(row[4]) == len(text):
            characters = [around(quad) for quad in row[3]]
            for match in WORD.finditer(text):
                boxes = characters[match.start() : match.end()]
                union = [
                    min(b[0] for b in boxes),
                    min(b[1] for b in boxes),
                    max(b[2] for b in boxes),
                    max(b[3] for b in boxes),
                ]
                words.append({"text": match.group(), "box": fit(union, width, height)})
        box = fit(around(row[0]), width, height)
        lines.append({"text": text.strip(), "box": box, "words": words})
    return lines


def candidate_iou(lines: Sequence[ff.Line], accepted: Sequence[Sequence[float]]) -> float:
    """The best IoU with an accepted box that any candidate reaches.

    The candidates are the example's own: every OCR line and every part of one (`ff.parts`).
    """
    pieces = (piece for line in lines for piece in ff.parts(line))
    return max((best_iou(piece.box, accepted) for piece in pieces), default=0.0)


def render(pdf: Path, page: int, target: Path) -> None:
    """Save page `page` of `pdf` (counted from 1) as a PNG at `DPI`."""
    import pypdfium2

    document = pypdfium2.PdfDocument(pdf)
    try:
        if document.get_formtype():  # filled form fields are drawn only after this
            document.init_forms()
        document[page - 1].render(scale=DPI / 72).to_pil().save(target)
    finally:
        document.close()


def page_count(pdf: Path) -> int:
    import pypdfium2

    document = pypdfium2.PdfDocument(pdf)
    try:
        return len(document)
    finally:
        document.close()


# --------------------------------------------------------------------------- the datasets


def extractbench_rows(
    wanted: Mapping[str, Mapping[str, Sequence[Sequence[Any]]]], out: Path
) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    def fetch(name: str) -> Path:
        return Path(hf_hub_download(EB_REPO, name, repo_type="dataset", revision=EB_REV))

    with fetch(EB_CASES).open() as file:
        cases = {case["id"]: case for case in map(json.loads, file)}
    (out / "images" / "extractbench").mkdir(parents=True, exist_ok=True)
    rows = []
    for part, groups in wanted.items():
        for listed, ids in groups.items():
            for case_id, key in ids:
                case = cases[case_id]
                label, group, page, boxes = extractbench_field(case, key)
                pdf = fetch(case["pdf"])
                if group != listed or (group == "blank" and page_count(pdf) != 1):
                    raise SystemExit(f"{case_id} {key} is not the {listed} field rows.json lists")
                name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(case["pdf"]).stem) + f"_p{page}"
                image = out / "images" / "extractbench" / f"{name}.png"
                if not image.exists():
                    render(pdf, page, image)
                rows.append(
                    {
                        "id": f"extractbench/{case_id}/{key}",
                        "set": "extractbench",
                        "part": part,
                        "group": group,
                        "label": label,
                        "field": describe(label),
                        "page": f"pages/extractbench/{name}.json",
                        "image": f"images/extractbench/{name}.png",
                        "boxes": boxes,
                    }
                )
    return rows


def funsd_archive(target: Path) -> zipfile.ZipFile:
    """The FUNSD archive, downloaded to `target` once and checked against the pinned hash."""
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(FUNSD_URL, timeout=600) as response:
            target.write_bytes(response.read())
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != FUNSD_SHA256:
        raise SystemExit(f"{target} is not the FUNSD archive this evaluation pins: {digest}")
    return zipfile.ZipFile(target)


def funsd_rows(
    wanted: Mapping[str, Mapping[str, Sequence[Sequence[Any]]]], out: Path
) -> list[dict[str, Any]]:
    from PIL import Image

    archive = funsd_archive(out / "downloads" / "funsd.zip")
    folders = {}
    for name in archive.namelist():
        found = re.fullmatch(
            r"dataset/(training_data|testing_data)/annotations/([^/]+)\.json", name
        )
        if found:
            folders[found.group(2)] = f"dataset/{found.group(1)}"
    (out / "images" / "funsd").mkdir(parents=True, exist_ok=True)
    rows, forms, sizes = [], {}, {}
    for part, groups in wanted.items():
        for listed, ids in groups.items():
            for stem, entity in ids:
                if stem not in forms:
                    annotations = archive.read(f"{folders[stem]}/annotations/{stem}.json")
                    forms[stem] = json.loads(annotations)["form"]
                    image = out / "images" / "funsd" / f"{stem}.png"
                    if not image.exists():
                        image.write_bytes(archive.read(f"{folders[stem]}/images/{stem}.png"))
                    with Image.open(image) as opened:
                        sizes[stem] = opened.size
                label, group, boxes = funsd_field(forms[stem], entity)
                if group != listed:
                    raise SystemExit(f"{stem} {entity} is not the {listed} field rows.json lists")
                width, height = sizes[stem]
                rows.append(
                    {
                        "id": f"funsd/{stem}/{entity}",
                        "set": "funsd",
                        "part": part,
                        "group": group,
                        "label": label,
                        "field": describe(label),
                        "page": f"pages/funsd/{stem}.json",
                        "image": f"images/funsd/{stem}.png",
                        "boxes": [
                            [left / width, top / height, right / width, bottom / height]
                            for left, top, right, bottom in boxes
                        ],
                    }
                )
    return rows


# --------------------------------------------------------------------------- the build


def read_pages(rows: Sequence[Mapping[str, Any]], out: Path) -> None:
    """Run the OCR on every page that has no page file yet."""
    todo = sorted({(row["page"], row["image"]) for row in rows if not (out / row["page"]).exists()})
    if not todo:
        return
    import numpy as np
    from PIL import Image
    from rapidocr_onnxruntime import RapidOCR

    engine = RapidOCR()
    for number, (page, image) in enumerate(todo, start=1):
        with Image.open(out / image) as opened:
            width, height = opened.size
            result, _ = engine(np.asarray(opened.convert("RGB")), return_word_box=True)
        lines = page_lines(result or [], width, height)
        (out / page).parent.mkdir(parents=True, exist_ok=True)
        (out / page).write_text(
            json.dumps({"width": width, "height": height, "lines": lines}, ensure_ascii=False)
        )
        if number % 25 == 0 or number == len(todo):
            print(f"[data] OCR: {number} of {len(todo)} pages", flush=True)


def versions() -> dict[str, Any]:
    out: dict[str, Any] = {"python": platform.python_version(), "machine": platform.machine()}
    for library in LIBRARIES:
        try:
            out[library] = importlib.metadata.version(library)
        except importlib.metadata.PackageNotFoundError:
            continue  # one of the two OpenCV builds is installed, not both
    out["revisions"] = {EB_REPO: EB_REV, FUNSD_URL: f"sha256:{FUNSD_SHA256}"}
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", type=Path, required=True, help="the folder to build into")
    parser.add_argument("--sets", default="extractbench,funsd")
    args = parser.parse_args(argv)

    wanted = json.loads(ROWS.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for name in args.sets.split(","):
        rows += (extractbench_rows if name == "extractbench" else funsd_rows)(
            wanted[name], args.out
        )
        print(f"[data] {name}: {sum(row['set'] == name for row in rows)} rows", flush=True)
    read_pages(rows, args.out)

    pages: dict[str, list[ff.Line]] = {}
    for row in rows:
        if row["page"] not in pages:
            pages[row["page"]] = ff.read_page(json.loads((args.out / row["page"]).read_text()))
        row["lines"] = len(pages[row["page"]])
        row["candidate_iou"] = round(candidate_iou(pages[row["page"]], row["boxes"]), 4)
    with (args.out / "rows.jsonl").open("w") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts: dict[str, Any] = {}
    for row in rows:
        block = counts.setdefault(row["set"], {}).setdefault(
            row["part"], {"filled": 0, "blank": 0, "pages": set(), "reached": 0}
        )
        block[row["group"]] += 1
        block["pages"].add(row["page"])
        block["reached"] += row["group"] == "filled" and row["candidate_iou"] >= 0.5
    for parts in counts.values():
        for block in parts.values():
            block["pages"] = len(block["pages"])
            # how often some candidate, an OCR line or a part of one, reaches IoU 0.5
            block["candidate_reaches"] = round(
                100 * block.pop("reached") / max(block["filled"], 1), 1
            )
    summary = {"rows": counts, "dpi": DPI, "versions": versions()}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
