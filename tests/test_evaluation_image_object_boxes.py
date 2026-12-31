"""Offline tests for evaluation/image_object_boxes: no model and no download.

A stub stands in for `urllib.request.urlopen`. It checks every request against the server's own
request model and answers the way a model that knows each object's box would, so the run is
tested through the example's real client.
"""

from __future__ import annotations

import io
import json
import shutil
import urllib.error
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from evaluation.image_object_boxes import data, metrics, run
from examples.image_object_boxes import find_boxes as fb
from examples.image_object_boxes import make_sample
from strands_decider.core import Request

MUG, CLOCK = make_sample.BOXES["mug"], make_sample.BOXES["clock"]


# --------------------------------------------------------------------------- rows.json


def test_rows_file_lists_each_phrase_once_with_the_counts_the_readme_gives() -> None:
    wanted = json.loads(data.ROWS.read_text())
    counts = {
        part: {group: len(ids) for group, ids in groups.items()} for part, groups in wanted.items()
    }
    assert counts == {
        "dev": {"present": 600, "absent": 300},
        "test": {"present": 400, "absent": 200},
    }
    questions = [question for groups in wanted.values() for question, _ in groups["present"]]
    sentences = [sentence for groups in wanted.values() for sentence in groups["absent"]]
    assert len(questions) == len(set(questions)) and len(sentences) == len(set(sentences))


# --------------------------------------------------------------------------- the rows


QUESTIONS = {
    "7": {
        "question_id": "7",
        "answer": ["left giraffe", "the giraffe on the left"],
        "bbox": [10.0, 20.0, 30.0, 40.0],
        "file_name": "COCO_train2014_000000000072_3.jpg",
    }
}
REFS = [
    {
        "image_id": 72,
        "no_target": True,
        "sentences": [{"sent_id": 5, "sent": "the zebra"}, {"sent_id": 6, "sent": "a red car"}],
    },
    {"image_id": 72, "no_target": False, "sentences": [{"sent_id": 8, "sent": "a giraffe"}]},
    {"image_id": 99, "no_target": True, "sentences": [{"sent_id": 9, "sent": "a boat"}]},
]


def test_build_reads_each_row_from_its_identifier() -> None:
    wanted: dict[str, dict[str, list[Any]]] = {
        "dev": {"present": [["7", 1]], "absent": [6]},
        "test": {"present": [], "absent": []},
    }
    assert data.build(wanted, QUESTIONS, REFS) == [
        {
            "id": "refcoco/7/1",
            "part": "dev",
            "group": "present",
            "phrase": "the giraffe on the left",
            "image": "images/72.jpg",
            "box": [10.0, 20.0, 40.0, 60.0],
        },
        {
            "id": "grefcoco/6",
            "part": "dev",
            "group": "absent",
            "phrase": "a red car",
            "image": "images/72.jpg",
            "box": None,
        },
    ]


@pytest.mark.parametrize(
    ("sentence", "message"), [(8, "describes an object"), (9, "does not hold")]
)
def test_build_refuses_a_phrase_that_is_not_an_absent_one_of_the_shard(
    sentence: int, message: str
) -> None:
    wanted = {"dev": {"present": [], "absent": [sentence]}}
    with pytest.raises(ValueError, match=message):
        data.build(wanted, QUESTIONS, REFS)


# --------------------------------------------------------------------------- the scores


def record(group: str, present: float, look: float = 0.0, pick: float = 0.0) -> dict[str, Any]:
    request = {"input_tokens": 2000, "latency_ms": 600.0, "wall_ms": 620.0}
    out: dict[str, Any] = {"group": group, "present": present, "look_box": [0, 0, 10, 10]}
    out["requests"] = {"look": [request]}
    if group == "present":
        out.update(look_iou=look, pick_iou=pick, pick_box=[0, 0, 10, 10 if look == pick else 12])
        second = {**request, "input_tokens": 300, "latency_ms": 200.0}
        out["requests"]["pick"] = [request, second] if look != pick else [request]
    return out


def test_iou() -> None:
    assert metrics.iou([0, 0, 2, 2], [1, 0, 3, 2]) == pytest.approx(1 / 3)
    assert metrics.iou(None, [0, 0, 1, 1]) == 0.0
    assert metrics.iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0.0


def test_presence_and_the_cutoff_from_dev() -> None:
    records = [
        record("present", 0.9, 0.8, 0.8),
        record("present", 0.4, 0.8, 0.8),
        record("absent", 0.35),
        record("absent", 0.1),
        {"group": "absent", "error": "HTTP 500"},
    ]
    assert metrics.presence(records, 0.3) == (100.0, pytest.approx(100 / 3))
    assert metrics.presence(records, 0.5) == (50.0, pytest.approx(200 / 3))
    # 0.4 keeps both real phrases and drops both absent ones that were answered
    assert metrics.best_cutoff(records) == 0.4
    assert metrics.balanced_accuracy(records, 0.4) == pytest.approx((100 + 200 / 3) / 2)


def test_summarise_scores_both_boxes_with_and_without_the_cutoff() -> None:
    records = [
        record("present", 0.9, 0.8, 0.8),
        record("present", 0.2, 0.3, 0.6),
        {"group": "present", "error": "HTTP 500"},
        record("absent", 0.1),
    ]
    summary = metrics.summarise(records, 0.3)
    assert (summary["phrases"], summary["absent"], summary["errors"]) == (3, 1, 1)
    assert (summary["one_request"], summary["with_pick"]) == (33.3, 66.7)
    assert (summary["one_request_iou75"], summary["with_pick_iou75"]) == (33.3, 33.3)
    assert (summary["one_request_at_cutoff"], summary["with_pick_at_cutoff"]) == (33.3, 33.3)
    assert (summary["box_kept"], summary["no_box_when_absent"]) == (33.3, 100.0)
    assert summary["balanced_accuracy"] == 66.7
    assert (summary["pick_asked"], summary["pick_changed"]) == (50.0, 50.0)
    assert (summary["look_input_tokens"], summary["look_server_seconds"]) == (2000, 0.6)
    assert (summary["pick_input_tokens"], summary["pick_server_seconds"]) == (300, 0.2)
    low, high = summary["with_pick_interval"]
    assert low <= summary["with_pick"] <= high
    assert metrics.interval([]) == [0.0, 0.0]


# --------------------------------------------------------------------------- the run


def on_grid(box: tuple[float, ...]) -> fb.Box:
    """A pixel box of the 960 x 640 sample as the nearest positions: ymin, xmin, ymax, xmax."""
    left, top, right, bottom = box
    ymin, xmin, ymax, xmax = (
        round(1000 * value / size / fb.STEP) * fb.STEP
        for value, size in ((top, 640), (left, 960), (bottom, 640), (right, 960))
    )
    return ymin, xmin, ymax, xmax


class Reply:
    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.payload = payload

    def __enter__(self) -> Reply:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self.payload).encode()


class StubServer:
    """Stands in for `urlopen`. `objects` maps a phrase to its box in positions. `decoys` maps a
    phrase to a wrong position for xmax, which the first request prefers slightly."""

    def __init__(self, objects: Mapping[str, fb.Box], decoys: Mapping[str, int]) -> None:
        self.objects, self.decoys, self.failing = objects, decoys, ""
        self.posts: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, request: Any, timeout: float | None = None) -> Reply:
        if isinstance(request, str):  # the health check
            return Reply({"status": "ok", "model": "stub"})
        body = json.loads(request.data)
        Request.model_validate(body)
        self.posts.append((request.full_url, body))
        answers: dict[str, dict[str, Any]] = {}
        for key, question in body["questions"].items():
            text = question["instructions"]
            if self.failing and self.failing in text:
                error = io.BytesIO(b"out of memory")
                raise urllib.error.HTTPError(request.full_url, 500, "error", None, error)  # type: ignore[arg-type]
            phrase = next((p for p in self.objects if fb.describe(p) in text), None)
            kind = key.split(":")[1]
            if kind == "present":
                answers[key] = {"type": "noul", "noul": 0.9 if phrase else 0.1}
            elif kind == "pick":
                assert phrase is not None
                options, right = question["criteria"], fb.option_name(self.objects[phrase])
                share = {o: 0.8 if o == right else 0.2 / (len(options) - 1) for o in options}
                answers[key] = {"type": "choice", "probabilities": share}
            else:
                box = self.objects[phrase] if phrase else (0, 0, 1000, 1000)
                peaks = {box[fb.SIDES.index(kind)]: 0.5}
                decoy = self.decoys.get(phrase or "")
                if kind == "xmax" and decoy is not None:
                    peaks = {decoy: 0.5, box[3]: 0.4}
                rest = (1 - sum(peaks.values())) / (len(fb.POSITIONS) - len(peaks))
                share = {p: peaks.get(int(p), rest) for p in fb.POSITIONS}
                answers[key] = {"type": "choice", "probabilities": share}
        usage = {"input_tokens": 2000 + len(body["questions"]), "output_tokens": 1}
        return Reply({"model": "stub", "answers": answers, "usage": usage, "latency_ms": 12.5})


@pytest.fixture
def built(tmp_path: Path) -> Path:
    """A data folder as data.py writes it: the sample image, and three phrases about it."""
    folder = tmp_path / "data"
    (folder / "images").mkdir(parents=True)
    shutil.copy(fb.SAMPLE, folder / "images" / "1.jpg")
    phrases = [
        ("refcoco/1/0", "dev", "present", "the red mug", list(MUG)),
        ("refcoco/2/0", "test", "present", "the clock on the wall", list(CLOCK)),
        ("grefcoco/3", "dev", "absent", "the green bicycle", None),
    ]
    with (folder / "rows.jsonl").open("w") as file:
        for name, part, group, phrase, box in phrases:
            row = {"id": name, "part": part, "group": group, "phrase": phrase, "box": box}
            file.write(json.dumps({**row, "image": "images/1.jpg"}) + "\n")
    (folder / "summary.json").write_text(json.dumps({"versions": {"pyarrow": "26.0.1"}}))
    return folder


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> StubServer:
    objects = {"the red mug": on_grid(MUG), "the clock on the wall": on_grid(CLOCK)}
    stub = StubServer(objects, {"the clock on the wall": 1000})
    monkeypatch.setattr("urllib.request.urlopen", stub)
    return stub


def records_of(out: Path) -> dict[str, dict[str, Any]]:
    with (out / "records.jsonl").open() as file:
        return {r["id"]: r for r in map(json.loads, file)}


def test_run_records_each_phrase_and_scores_them(
    built: Path, server: StubServer, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    assert run.main(["--data", str(built), "--out", str(out), "--url", "http://stub"]) == 0
    records = records_of(out)
    mug, clock, bicycle = records["refcoco/1/0"], records["refcoco/2/0"], records["grefcoco/3"]
    assert mug["look_iou"] > 0.8 and mug["pick_box"] == mug["look_box"]
    assert len(mug["requests"]["look"]) == 1 and len(mug["requests"]["pick"]) == 1
    # the first request alone runs to the image's right edge, and the pick takes the box back
    assert clock["look_iou"] < 0.5 < clock["pick_iou"] and clock["pick_score"] == 0.8
    assert [r["input_tokens"] for r in clock["requests"]["pick"]] == [2005, 2001]
    assert bicycle["present"] == 0.1 and bicycle["look_box"] is not None
    assert "pick_box" not in bicycle and list(bicycle["requests"]) == ["look"]
    text = (out / "records.jsonl").read_text()
    assert "mug" not in text and "clock" not in text and "bicycle" not in text

    summary = json.loads((out / "summary.json").read_text())
    assert summary["phrases"] == {"asked": 3, "answered": 3}
    scores = summary["scores"]
    assert (scores["dev"]["one_request"], scores["dev"]["no_box_when_absent"]) == (100.0, 100.0)
    assert (scores["test"]["one_request"], scores["test"]["with_pick"]) == (0.0, 100.0)
    assert scores["test"]["pick_asked"] == 100.0 and scores["test"]["pick_changed"] == 100.0
    assert scores["dev_cutoff"] == 0.9 and scores["test_at_dev_cutoff"]["cutoff"] == 0.9

    asked = len(server.posts)  # a second run finds every phrase answered
    assert run.main(["--data", str(built), "--out", str(out), "--url", "http://stub"]) == 0
    assert len(server.posts) == asked


def test_a_failed_request_is_a_record_and_is_asked_again(
    built: Path, server: StubServer, tmp_path: Path
) -> None:
    out, arguments = tmp_path / "out", ["--data", str(built), "--url", "http://one,http://two"]
    server.failing = "the red mug"
    assert run.main([*arguments, "--out", str(out)]) == 0
    assert "refused the request (500): out of memory" in records_of(out)["refcoco/1/0"]["error"]
    summary = json.loads((out / "summary.json").read_text())
    assert (summary["scores"]["dev"]["errors"], summary["scores"]["dev"]["one_request"]) == (1, 0.0)
    assert {url.split("/v1/")[0] for url, _ in server.posts} <= {"http://one", "http://two"}

    server.failing = ""
    assert run.main([*arguments, "--out", str(out)]) == 0
    assert records_of(out)["refcoco/1/0"]["look_iou"] > 0.8
    summary = json.loads((out / "summary.json").read_text())
    assert summary["scores"]["dev"]["errors"] == 0


def test_a_missing_server_stops_the_run(
    built: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(request: Any, timeout: float | None = None) -> Reply:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", refused)
    with pytest.raises(SystemExit, match="no server at http://stub"):
        run.main(["--data", str(built), "--out", str(tmp_path / "out"), "--url", "http://stub"])
