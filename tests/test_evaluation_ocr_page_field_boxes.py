"""Offline tests for evaluation/ocr_page_field_boxes: no model, no OCR engine, no download.

A stub stands in for `urllib.request.urlopen`. It checks every request against the server's own
request model and answers the way a model that knows where each value is would, so the run is
tested through the example's real client.
"""

from __future__ import annotations

import io
import json
import shutil
import urllib.error
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from evaluation.ocr_page_field_boxes import data, metrics, run
from examples.ocr_page_field_boxes import find_fields as ff
from strands_decider.core import Request

DATE_LINE = "Invoice date: March 4, 2027"


# --------------------------------------------------------------------------- rows.json


def test_rows_file_lists_each_field_once_with_the_counts_the_readme_gives() -> None:
    wanted = json.loads(data.ROWS.read_text())
    counts = {
        name: {
            part: {group: len(ids) for group, ids in groups.items()}
            for part, groups in parts.items()
        }
        for name, parts in wanted.items()
    }
    assert counts == {
        "extractbench": {
            "dev": {"filled": 195, "blank": 65},
            "test": {"filled": 300, "blank": 100},
        },
        "funsd": {"dev": {"filled": 195, "blank": 65}, "test": {"filled": 270, "blank": 332}},
    }
    for parts in wanted.values():
        ids = [tuple(i) for groups in parts.values() for group in groups.values() for i in group]
        assert len(ids) == len(set(ids))


# --------------------------------------------------------------------------- the fields


def test_label_and_description() -> None:
    assert data.label_of("  Date  of\nbirth : ") == "Date of birth"
    assert data.describe("Date") == 'the value filled in for "Date"'
    assert data.describe('Say "when"') == 'the value filled in for "Say \\"when\\""'


def entity(number: int, label: str, text: str, links: list[list[int]]) -> dict[str, Any]:
    box = [10 * number, 20, 10 * number + 8, 30]
    return {"id": number, "label": label, "text": text, "linking": links, "box": box}


def test_funsd_field_is_filled_by_one_answer_and_blank_without_a_link() -> None:
    form = [
        entity(0, "question", "Date:", [[0, 1]]),
        entity(1, "answer", "3/4/98", [[0, 1]]),
        entity(2, "question", "Fax ", []),
        entity(3, "question", "Names", [[3, 4], [3, 5]]),
        entity(4, "answer", "Ann", [[3, 4]]),
        entity(5, "answer", "Bo", [[3, 5]]),
        entity(6, "header", "FORM", []),
    ]
    assert data.funsd_field(form, 0) == ("Date", "filled", [[10.0, 20.0, 18.0, 30.0]])
    assert data.funsd_field(form, 2) == ("Fax", "blank", [])
    with pytest.raises(ValueError, match="more than one answer"):
        data.funsd_field(form, 3)
    with pytest.raises(ValueError, match="not a question"):
        data.funsd_field(form, 6)


def case(expected: Any, rule: Mapping[str, Any]) -> dict[str, Any]:
    schema = {"properties": {"total": {"title": "Total  due:", "type": "number"}}}
    return {
        "id": "short/a",
        "pdf": "docs/short/a.pdf",
        "data_schema": json.dumps(schema),
        "expected_output": json.dumps({"total": expected}),
        "field_rules": json.dumps({"total": rule}),
    }


def test_extractbench_field_takes_the_verified_boxes_on_the_first_evidence_page() -> None:
    evidence = [
        {"page": 2, "bbox": [0.1, 0.2, 0.3, 0.05]},
        {"page": 3, "bbox": [0.5, 0.5, 0.1, 0.1]},
        {"page": 2, "bbox": [0.6, 0.2, 0.25, 0.05]},
        {"page": 2, "bbox": [0.6, 0.2, 0.0, 0.05]},  # an empty box is not evidence
    ]
    rule = {"evidence": evidence, "verified": True, "verified_by": "human"}
    label, group, page, boxes = data.extractbench_field(case(12.5, rule), "total")
    assert (label, group, page) == ("Total due", "filled", 2)
    assert boxes == [pytest.approx([0.1, 0.2, 0.4, 0.25]), pytest.approx([0.6, 0.2, 0.85, 0.25])]
    assert data.extractbench_field(case(None, {}), "total") == ("Total due", "blank", 1, [])
    with pytest.raises(ValueError, match="no evidence box"):
        data.extractbench_field(case(12.5, {**rule, "verified_by": "model"}), "total")


def test_funsd_rows_come_from_the_archive_with_boxes_in_page_fractions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    form = [
        entity(0, "question", "Date:", [[0, 1]]),
        entity(1, "answer", "3/4/98", [[0, 1]]),
        entity(2, "question", "Fax", []),
    ]
    scan = io.BytesIO()
    Image.new("L", (200, 100), "white").save(scan, format="PNG")
    with zipfile.ZipFile(tmp_path / "funsd.zip", "w") as archive:
        archive.writestr("dataset/testing_data/annotations/a.json", json.dumps({"form": form}))
        archive.writestr("dataset/testing_data/images/a.png", scan.getvalue())
    monkeypatch.setattr(
        data, "funsd_archive", lambda target: zipfile.ZipFile(tmp_path / "funsd.zip")
    )

    wanted = {"dev": {"filled": [["a", 0]], "blank": [["a", 2]]}}
    filled, blank = data.funsd_rows(wanted, tmp_path)
    assert filled == {
        "id": "funsd/a/0",
        "set": "funsd",
        "part": "dev",
        "group": "filled",
        "label": "Date",
        "field": 'the value filled in for "Date"',
        "page": "pages/funsd/a.json",
        "image": "images/funsd/a.png",
        "boxes": [[0.05, 0.2, 0.09, 0.3]],
    }
    assert (blank["id"], blank["group"], blank["boxes"]) == ("funsd/a/2", "blank", [])
    assert (tmp_path / "images" / "funsd" / "a.png").read_bytes() == scan.getvalue()
    with pytest.raises(SystemExit, match="a 2 is not the filled field"):
        data.funsd_rows({"dev": {"filled": [["a", 2]]}}, tmp_path)


# --------------------------------------------------------------------------- the pages


def quad(left: float, top: float, right: float, bottom: float) -> list[list[float]]:
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def test_page_lines_cut_words_from_the_character_boxes() -> None:
    text = "Date: 3/4"
    characters = [quad(100 + 10 * k, 50, 109 + 10 * k, 70) for k in range(len(text))]
    result = [
        [quad(100, 50, 190, 70), text, 0.99, characters, list(text)],
        [quad(100, 90, 300, 110), "no characters", 0.9, characters[:3], list("abc")],
        [quad(100, 130, 300, 150), "   ", 0.9, [], []],
        [quad(-4, 190, 1004, 210), " over the edge ", 0.9],
    ]
    lines = data.page_lines(result, 1000, 500)
    assert [line["text"] for line in lines] == [text, "no characters", "over the edge"]
    assert [word["text"] for word in lines[0]["words"]] == ["Date", ":", "3", "/", "4"]
    assert lines[0]["words"][0]["box"] == [0.1, 0.1, 0.139, 0.14]
    assert lines[1]["words"] == [] and lines[2]["words"] == []
    assert lines[2]["box"] == [0.0, 0.38, 1.0, 0.42]
    read = ff.read_page({"lines": lines})  # the example accepts the page as it is
    assert [piece.text for piece in ff.parts(read[0])][:3] == [text, "Date", "3"]


def test_fit_keeps_a_box_inside_the_page_and_never_empty() -> None:
    assert data.fit([10, 20, 10, 20], 100, 100) == [0.09, 0.19, 0.11, 0.21]
    assert data.fit([-5, -5, 105, 105], 100, 100) == [0.0, 0.0, 1.0, 1.0]


def sample() -> tuple[list[ff.Line], ff.Line]:
    lines = ff.read_page(json.loads(ff.SAMPLE.read_text()))
    return lines, next(line for line in lines if line.text == DATE_LINE)


def date_box() -> list[float]:
    """Where the sample page's invoice date is: the last three words of its line."""
    boxes = [word.box for word in sample()[1].words[-3:]]
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        boxes[-1][2],
        max(b[3] for b in boxes),
    ]


def test_candidate_iou_is_the_best_a_line_or_a_part_reaches() -> None:
    lines, _ = sample()
    assert data.candidate_iou(lines, [date_box()]) == pytest.approx(1.0)
    assert data.candidate_iou(lines, [[0.0, 0.0, 0.001, 0.001]]) == 0.0
    assert data.candidate_iou([], [date_box()]) == 0.0


# --------------------------------------------------------------------------- the scores


def record(group: str, present: float, iou: float = 0.0, **more: Any) -> dict[str, Any]:
    request = {"kind": "line", "input_tokens": 1000, "latency_ms": 500.0, "wall_ms": 520.0}
    return {
        "group": group,
        "present": present,
        "box": [0.1, 0.1, 0.2, 0.2],
        "iou": iou,
        "line_iou": more.pop("line_iou", iou),
        "candidate_iou": 1.0,
        "lines": 40,
        "requests": [request, {**request, "kind": "part", "input_tokens": 200}],
        **more,
    }


def test_iou() -> None:
    assert metrics.iou([0, 0, 2, 2], [1, 0, 3, 2]) == pytest.approx(1 / 3)
    assert metrics.iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0.0
    assert metrics.best_iou(None, [[0, 0, 1, 1]]) == 0.0
    assert metrics.best_iou([0, 0, 1, 1], [[5, 5, 6, 6], [0, 0, 1, 1]]) == 1.0
    assert metrics.best_iou([0, 0, 1, 1], []) == 0.0


def test_a_field_is_right_by_its_group_and_the_cutoff() -> None:
    filled, blank = record("filled", 0.9, 0.6), record("blank", 0.4)
    assert metrics.right(filled, 0.5) and not metrics.right(filled, 0.95)
    assert not metrics.right(filled, 0.5, at=0.75)
    assert metrics.right(blank, 0.5) and not metrics.right(blank, 0.3)
    failed = {"group": "blank", "error": "HTTP 500"}
    assert not metrics.right(failed, 0.5) and not metrics.right({**failed, "group": "filled"}, 0.5)
    assert metrics.right({**blank, "present": 0.9, "box": None}, 0.5)  # a page with no line
    records = [filled, blank, record("filled", 0.8, 0.2), failed]
    assert metrics.shares(records, 0.5) == (50.0, 50.0)
    assert metrics.score(records, 0.5) == 50.0


def test_best_cutoff_is_the_lowest_of_the_best() -> None:
    records = [
        record("filled", 0.9, 0.8),
        record("filled", 0.7, 0.8),
        record("blank", 0.6),
        record("blank", 0.2),
        {"group": "blank", "error": "HTTP 500"},
    ]
    # 0.7 keeps both filled fields and empties both blank ones. 0.9 would lose a filled one.
    assert metrics.best_cutoff(records) == 0.7
    assert metrics.best_cutoff([record("filled", 0.9, 0.8)]) == 0.0


def test_interval_is_repeatable_and_holds_the_score() -> None:
    records = [record("filled", 0.9, 0.8 if k % 3 else 0.1) for k in range(60)]
    records += [record("blank", 0.3 if k % 4 else 0.8) for k in range(20)]
    low, high = metrics.interval(records, 0.5)
    assert (low, high) == metrics.interval(records, 0.5)
    assert low < metrics.score(records, 0.5) < high


def test_summarise_counts_the_second_request_only_for_a_present_field() -> None:
    records = [
        record("filled", 0.9, 0.8, line_iou=0.3),
        record("blank", 0.1),
        {"group": "filled", "error": "HTTP 500", "candidate_iou": 0.2},
    ]
    assert [len(metrics.sent(r, 0.5)) for r in records[:2]] == [2, 1]
    summary = metrics.summarise(records, 0.5)
    assert summary["fields"] == 3 and summary["errors"] == 1
    assert (summary["value_boxed"], summary["blank_left_empty"]) == (50.0, 100.0)
    assert summary["value_boxed_iou75"] == 50.0 and summary["first_request_alone"] == 0.0
    assert summary["score"] == 62.5 and summary["candidate_reaches"] == 50.0
    assert (summary["requests"], summary["input_tokens"]) == (1.5, 1100.0)
    assert (summary["server_seconds"], summary["wall_seconds"]) == (0.75, 0.78)


# --------------------------------------------------------------------------- the run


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
    """Stands in for `urlopen`. `values` maps a field's description to where its value is:
    the OCR line as `ff.listed` shows it, and the value's text."""

    def __init__(self, values: Mapping[str, tuple[str, str]], failing: str = "") -> None:
        self.values, self.failing = values, failing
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
            known = next((v for field, v in self.values.items() if field in text), None)
            if key.endswith(":present"):
                answers[key] = {"type": "noul", "noul": 0.9 if known else 0.1}
                continue
            options = question["criteria"]
            right = known[key.endswith(":part")] if known else None
            even = 1 / len(options)
            share = {
                o: (0.8 if text == right else 0.2 / (len(options) - 1))
                if right in options.values()
                else even
                for o, text in options.items()
            }
            answers[key] = {"type": "choice", "probabilities": share}
        usage = {"input_tokens": 1000 + len(body["questions"]), "output_tokens": 1}
        return Reply({"model": "stub", "answers": answers, "usage": usage, "latency_ms": 12.5})


@pytest.fixture
def built(tmp_path: Path) -> Path:
    """A data folder as data.py writes it: the sample page, and three fields of it."""
    folder = tmp_path / "data"
    folder.mkdir()
    shutil.copy(ff.SAMPLE, folder / "page.json")
    shutil.copy(ff.SAMPLE_IMAGE, folder / "page.png")
    fields = [
        ("date", "dev", "filled", "the invoice date", [date_box()]),
        ("order", "dev", "blank", "the purchase order number", []),
        ("total", "test", "filled", "the total amount due", [[0.0, 0.0, 0.01, 0.01]]),
    ]
    with (folder / "rows.jsonl").open("w") as file:
        for name, part, group, field, boxes in fields:
            row: dict[str, Any] = {"id": f"funsd/sample/{name}", "set": "funsd", "part": part}
            row["group"] = group
            row.update(field=field, page="page.json", image="page.png", boxes=boxes, lines=41)
            row["candidate_iou"] = 1.0 if name == "date" else 0.0
            file.write(json.dumps(row) + "\n")
    (folder / "summary.json").write_text(json.dumps({"versions": {"pypdfium2": "5.15.2"}}))
    return folder


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> StubServer:
    lines, line = sample()
    total = next(line for line in lines if line.text == "$1,284.50")
    stub = StubServer(
        {
            "the invoice date": (ff.listed(line), "March 4, 2027"),
            "the total amount due": (ff.listed(total), "$1,284.50"),
        }
    )
    monkeypatch.setattr("urllib.request.urlopen", stub)
    run.page_of.cache_clear()
    return stub


def records_of(out: Path) -> dict[str, dict[str, Any]]:
    with (out / "records.jsonl").open() as file:
        return {r["id"].rsplit("/", 1)[1]: r for r in map(json.loads, file)}


def test_run_records_each_field_and_scores_them(
    built: Path, server: StubServer, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    assert run.main(["--data", str(built), "--out", str(out), "--url", "http://stub"]) == 0
    records = records_of(out)
    date, order, total = records["date"], records["order"], records["total"]
    assert date["iou"] > 0.9 and date["line_iou"] < 0.6 and date["narrowed"]
    assert [r["kind"] for r in date["requests"]] == ["line", "part"]
    assert date["requests"][0]["input_tokens"] == 1002 and date["requests"][0]["latency_ms"] == 12.5
    assert order["present"] == 0.1 and order["box"] is not None  # asked with present=0
    assert total["iou"] == 0.0 and not total["narrowed"] and len(total["requests"]) == 1
    text = (out / "records.jsonl").read_text()
    assert "March" not in text and "Invoice" not in text and "1,284" not in text

    summary = json.loads((out / "summary.json").read_text())
    assert summary["fields"] == {"asked": 3, "answered": 3}
    assert summary["servers"] == [{"status": "ok", "model": "stub"}]
    scores = summary["scores"]["funsd"]
    assert (scores["dev"]["value_boxed"], scores["dev"]["blank_left_empty"]) == (100.0, 100.0)
    assert scores["dev"]["first_request_alone"] == 0.0 and scores["dev"]["requests"] == 1.5
    assert scores["test"]["value_boxed"] == 0.0 and scores["dev_cutoff"] == 0.9
    assert scores["test_at_dev_cutoff"]["cutoff"] == 0.9
    assert all("images" in body for _, body in server.posts if "field:present" in body["questions"])

    asked = len(server.posts)  # a second run finds every field answered
    assert run.main(["--data", str(built), "--out", str(out), "--url", "http://stub"]) == 0
    assert len(server.posts) == asked


def test_a_failed_request_is_a_record_and_is_asked_again(
    built: Path, server: StubServer, tmp_path: Path
) -> None:
    out, arguments = tmp_path / "out", ["--data", str(built), "--url", "http://stub", "--no-image"]
    server.failing = "the invoice date"
    assert run.main([*arguments, "--out", str(out)]) == 0
    assert "answered 500: out of memory" in records_of(out)["date"]["error"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["scores"]["funsd"]["dev"]["errors"] == 1
    assert summary["scores"]["funsd"]["dev"]["value_boxed"] == 0.0
    assert not any("images" in body for _, body in server.posts)

    server.failing = ""
    assert run.main([*arguments, "--out", str(out)]) == 0
    assert "error" not in records_of(out)["date"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["scores"]["funsd"]["dev"]["errors"] == 0


def test_fields_are_shared_among_servers_and_a_missing_server_stops_the_run(
    built: Path, server: StubServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, urls = tmp_path / "out", "http://one,http://two"
    assert run.main(["--data", str(built), "--out", str(out), "--url", urls, "--parts", "dev"]) == 0
    assert sorted(records_of(out)) == ["date", "order"]
    assert {url.split("/v1/")[0] for url, _ in server.posts} <= {"http://one", "http://two"}

    def refused(request: Any, timeout: float | None = None) -> Reply:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", refused)
    with pytest.raises(SystemExit, match="no server at http://one"):
        run.main(["--data", str(built), "--out", str(out), "--url", urls])
