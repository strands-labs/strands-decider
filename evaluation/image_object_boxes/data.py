"""Build the rows and images this evaluation asks about.

    pip install -e . pyarrow
    python -m evaluation.image_object_boxes.data --out data

A row is one phrase about one image. `rows.json` names every row by its public identifier, and
this script rebuilds the rest from two datasets, each at a pinned revision:

- RefCOCO (`lmms-lab-encoder/RefCOCO`, the first validation shard): a row of the shard is one
  object of a COCO image, with its box and the phrases people wrote for it. `rows.json` gives
  the row's `question_id` and which of its phrases is asked.
- gRefCOCO (`FudanCVL/gRefCOCO`): phrases that describe nothing in their image (`no_target`),
  on images of the same shard. `rows.json` gives the phrase's `sent_id`.

Writes <out>/rows.jsonl, <out>/images/<COCO image id>.jpg (the image file as the shard holds
it) and <out>/summary.json: the row counts and the versions used. The downloads are parsed,
never run.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REFCOCO_REPO = "lmms-lab-encoder/RefCOCO"
REFCOCO_REV = "a5dff0b3194715fda69b2d6a0d2aaafb41eaa407"
REFCOCO_FILE = "data/val-00000-of-00004.parquet"
GREFCOCO_REPO = "FudanCVL/gRefCOCO"
GREFCOCO_REV = "81eede59b3ac070049f597d023c0ff08d1fb80e9"
GREFCOCO_FILE = "grefs(unc).json"
ROWS = Path(__file__).with_name("rows.json")


def image_id(file_name: str) -> int:
    """The COCO image of a shard row, from a name such as COCO_train2014_000000580957_4.jpg."""
    return int(file_name.split("_")[2])


def phrase_row(part: str, question: Mapping[str, Any], index: int) -> dict[str, Any]:
    """One phrase of one RefCOCO row, with the object's box as [left, top, right, bottom]."""
    left, top, width, height = question["bbox"]
    image = image_id(question["file_name"])
    return {
        "id": f"refcoco/{question['question_id']}/{index}",
        "part": part,
        "group": "present",
        "phrase": question["answer"][index],
        "image": f"images/{image}.jpg",
        "box": [left, top, left + width, top + height],
    }


def absent_row(part: str, ref: Mapping[str, Any], sentence: Mapping[str, Any]) -> dict[str, Any]:
    """One gRefCOCO phrase that describes nothing in its image."""
    if not ref["no_target"]:
        raise ValueError(f"sentence {sentence['sent_id']} describes an object of its image")
    return {
        "id": f"grefcoco/{sentence['sent_id']}",
        "part": part,
        "group": "absent",
        "phrase": sentence["sent"],
        "image": f"images/{ref['image_id']}.jpg",
        "box": None,
    }


def build(
    wanted: Mapping[str, Mapping[str, Sequence[Any]]],
    questions: Mapping[str, Mapping[str, Any]],
    refs: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """The rows `wanted` lists, from the shard's rows by `question_id` and gRefCOCO's refs."""
    sentences = {s["sent_id"]: (ref, s) for ref in refs for s in ref["sentences"]}
    shard_images = {image_id(question["file_name"]) for question in questions.values()}
    rows = []
    for part, groups in wanted.items():
        rows += [phrase_row(part, questions[q], index) for q, index in groups["present"]]
        for sent_id in groups["absent"]:
            ref, sentence = sentences[sent_id]
            if ref["image_id"] not in shard_images:
                raise ValueError(f"sentence {sent_id} is about an image the shard does not hold")
            rows.append(absent_row(part, ref, sentence))
    return rows


def versions() -> dict[str, Any]:
    out: dict[str, Any] = {"python": platform.python_version(), "machine": platform.machine()}
    for library in ("pyarrow", "pillow"):
        out[library] = importlib.metadata.version(library)
    out["revisions"] = {REFCOCO_REPO: REFCOCO_REV, GREFCOCO_REPO: GREFCOCO_REV}
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", type=Path, required=True, help="the folder to build into")
    args = parser.parse_args(argv)

    import pyarrow.parquet as parquet
    from huggingface_hub import hf_hub_download

    def fetch(repo: str, name: str, revision: str) -> str:
        return hf_hub_download(repo, name, repo_type="dataset", revision=revision)

    shard = parquet.ParquetFile(fetch(REFCOCO_REPO, REFCOCO_FILE, REFCOCO_REV))
    columns = ["question_id", "answer", "bbox", "file_name"]
    questions = {q["question_id"]: q for q in shard.read(columns=columns).to_pylist()}
    with open(fetch(GREFCOCO_REPO, GREFCOCO_FILE, GREFCOCO_REV)) as file:
        refs = json.load(file)
    rows = build(json.loads(ROWS.read_text()), questions, refs)

    images = args.out / "images"
    images.mkdir(parents=True, exist_ok=True)
    needed = {row["image"] for row in rows}
    for group in range(shard.metadata.num_row_groups):  # the images, one row group at a time
        for cell in shard.read_row_group(group, columns=["file_name", "image"]).to_pylist():
            name = f"images/{image_id(cell['file_name'])}.jpg"
            if name in needed and not (args.out / name).exists():
                (args.out / name).write_bytes(cell["image"]["bytes"])
    missing = sorted(name for name in needed if not (args.out / name).exists())
    if missing:
        raise SystemExit(f"the shard holds no image for {missing[:5]}")

    with (args.out / "rows.jsonl").open("w") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts: dict[str, Any] = {}
    for row in rows:
        block = counts.setdefault(row["part"], {"present": 0, "absent": 0, "images": set()})
        block[row["group"]] += 1
        block["images"].add(row["image"])
    for block in counts.values():
        block["images"] = len(block["images"])
    summary = {"rows": counts, "versions": versions()}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
