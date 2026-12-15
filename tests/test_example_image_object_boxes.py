"""Offline tests for examples/image_object_boxes, against a deterministic stub.

The stub answers the way a model that knows each object's box would, and checks every request
against the server's own request model and image checks, so these tests pin the questions, the
image that is sent and how a box is read from the answers, without a model.
"""

from __future__ import annotations

import io
import json
from collections.abc import Mapping
from typing import Any

import pytest
from PIL import Image

from examples.image_object_boxes import find_boxes as fb
from strands_decider.core import Request, decode_image, resized_size
from strands_decider.core.images import MAX_SOFT_TOKENS, PATCH_SIZE, POOLING_KERNEL_SIZE

# The sample's objects as (left, top, right, bottom) in pixels of the 960 x 640 drawing.
DESK = {"mug": (410, 472, 536, 580), "clock": (120, 60, 260, 200), "plant": (700, 250, 860, 500)}


def on_grid(box: tuple[float, ...], width: int, height: int) -> fb.Box:
    """A pixel box as the nearest positions: ymin, xmin, ymax, xmax."""
    left, top, right, bottom = box
    ymin, xmin, ymax, xmax = (
        round(1000 * value / size / fb.STEP) * fb.STEP
        for value, size in ((top, height), (left, width), (bottom, height), (right, width))
    )
    return ymin, xmin, ymax, xmax


def spread(peaks: Mapping[int, float]) -> dict[str, float]:
    """A side's answer: the given probabilities at their positions, the rest shared evenly."""
    rest = (1 - sum(peaks.values())) / (len(fb.POSITIONS) - len(peaks))
    return {p: peaks.get(int(p), rest) for p in fb.POSITIONS}


class StubDecider:
    """`objects` maps a name to its box in positions. `decoys` maps (name, side) to a second
    position, which that side's answer prefers slightly over the right one."""

    def __init__(
        self, objects: Mapping[str, fb.Box], decoys: Mapping[tuple[str, str], int] | None = None
    ) -> None:
        self.objects = objects
        self.decoys = decoys or {}
        self.requests: list[dict[str, Any]] = []

    def ask(
        self, image: str, questions: Mapping[str, dict[str, Any]]
    ) -> Mapping[str, dict[str, Any]]:
        request = {"state": "", "images": [image], "questions": dict(questions)}
        Request.model_validate(request)
        self.requests.append(request)
        answers: dict[str, dict[str, Any]] = {}
        for key, question in questions.items():
            name, kind = key.split(":")
            if kind == "present":
                answers[key] = {"type": "noul", "noul": 0.9 if name in self.objects else 0.1}
            elif kind == "pick":
                options, right = question["criteria"], fb.option_name(self.objects[name])
                share = {o: 0.8 if o == right else 0.2 / (len(options) - 1) for o in options}
                answers[key] = {"type": "choice", "probabilities": share}
            else:
                value = self.objects.get(name, (0, 0, 1000, 1000))[fb.SIDES.index(kind)]
                peaks = {value: 0.5}
                if (name, kind) in self.decoys:
                    peaks = {self.decoys[name, kind]: 0.5, value: 0.4}
                answers[key] = {"type": "choice", "probabilities": spread(peaks)}
        return answers


@pytest.fixture
def desk() -> Image.Image:
    with Image.open(fb.SAMPLE) as opened:
        return fb.upright(opened)


def desk_stub(**decoys: int) -> StubDecider:
    objects = {name: on_grid(box, 960, 640) for name, box in DESK.items()}
    return StubDecider(objects, {tuple(key.split("_")): value for key, value in decoys.items()})


def test_sizes_match_the_package():
    assert fb.SOFT_TOKEN == PATCH_SIZE * POOLING_KERNEL_SIZE
    assert fb.MAX_SOFT_TOKENS == MAX_SOFT_TOKENS
    sizes = [(w, h) for w in (1, 31, 640, 960, 1280, 4032) for h in (1, 47, 480, 640, 3024)]
    for width, height in [*sizes, (20000, 3), (3, 20000)]:
        assert fb.server_size(width, height) == resized_size(width, height)


def test_image_goes_out_as_the_server_would_resize_it(desk):
    stub = desk_stub()
    fb.find_boxes(stub, desk, {"mug": "the red mug"})
    sent = decode_image(stub.requests[0]["images"][0])
    assert (sent.format, sent.width, sent.height) == ("JPEG", 960, 624)
    assert resized_size(sent.width, sent.height) == (sent.width, sent.height)
    assert sent.tokens <= MAX_SOFT_TOKENS


def test_one_request_boxes_every_phrase(desk):
    stub = desk_stub()
    phrases = {"mug": "the red mug", "clock": "the clock on the wall", "plant": "the plant"}
    results = fb.find_boxes(stub, desk, phrases)
    assert len(stub.requests) == 1
    assert len(stub.requests[0]["questions"]) == 5 * len(phrases)
    for name, truth in DESK.items():
        found = results[name]
        assert found.box is not None and found.positions == on_grid(truth, 960, 640)
        for got, want, size in zip(found.box, truth, (960, 640, 960, 640), strict=True):
            assert abs(got - want) <= size * fb.STEP / 2000
        assert found.look_score == 0.0625  # 0.5 for each side
        assert found.pick_score is None


def test_absent_phrase_gets_no_box_and_no_pick(desk):
    stub = desk_stub()
    results = fb.find_boxes(stub, desk, {"laptop": "the laptop"}, pick=True)
    assert results["laptop"] == fb.Found("the laptop", pytest.approx(0.1), None)
    assert len(stub.requests) == 1


def test_present_is_the_policy_knob(desk):
    results = fb.find_boxes(desk_stub(), desk, {"laptop": "the laptop"}, present=0.05)
    assert results["laptop"].box is not None


def test_question_wording():
    sentence = (
        'The bounding box of the object this phrase describes: "man on left" is '
        "[ymin, xmin, ymax, xmax], with coordinates normalized to 0-1000: 0 is the top or left "
        "border of the image and 1000 the bottom or right border."
    )
    side = fb.side_question(" man  on\nleft ", "xmax")
    assert side["instructions"] == f"{sentence} Which value is closest to xmax?"
    assert list(side["criteria"]) == [str(v) for v in range(0, 1001, 20)]
    assert fb.presence_question("man on left") == {
        "type": "noul",
        "instructions": 'The image shows the object this phrase describes: "man on left".',
    }
    pick = fb.pick_question("man on left", [(0, 20, 500, 400), (0, 20, 500, 980)])
    assert pick["instructions"] == f"{sentence} Which box is it?"
    assert list(pick["criteria"]) == ["[0, 20, 500, 400]", "[0, 20, 500, 980]"]


def test_low_side_stays_under_the_high_side():
    low = [0.0, 0.1, 0.0, 0.0, 0.9]
    high = [0.0, 0.0, 0.9, 0.0, 0.1]
    assert fb.best_pair(low, high) == (1, 2)  # 0.9 * 0.9 would put the low side past the high
    assert fb.best_pair([0.5, 0.5, 0.0], [0.0, 0.5, 0.5]) == (0, 1)  # ties: the earliest pair
    assert fb.best_pair([0.0, 1.0], [0.0, 1.0]) == (0, 1)  # a box always has a size


def test_peaks_keep_the_likeliest_positions_that_stand_apart():
    assert fb.peaks([0.0, 0.5, 0.0, 0.0, 0.3, 0.0, 0.2, 0.0]) == [1, 4]  # at most PICK_PEAKS
    assert fb.peaks([0.0, 0.5, 0.0, 0.01, 0.0]) == [1]  # the second is under PICK_FLOOR
    assert fb.peaks([0.3, 0.4, 0.3, 0.0, 0.0]) == [1]  # neighbors are one peak
    assert fb.peaks([0.01, 0.015, 0.01, 0.012]) == [1]  # none over the floor: the likeliest


def test_pick_moves_a_side_that_landed_on_another_object(desk):
    phrases = {"mug": "the red mug"}
    truth = on_grid(DESK["mug"], 960, 640)
    look = fb.find_boxes(desk_stub(mug_xmax=900), desk, phrases)["mug"]
    assert look.positions == (*truth[:3], 900)

    stub = desk_stub(mug_xmax=900)
    found = fb.find_boxes(stub, desk, phrases, pick=True)["mug"]
    assert found.positions == truth
    assert found.pick_score == pytest.approx(0.8)
    assert found.look_score == 0.05  # the look gave this box 0.5 * 0.5 * 0.5 * 0.4
    assert len(stub.requests) == 2
    assert stub.requests[1]["images"] == stub.requests[0]["images"]
    options = list(stub.requests[1]["questions"]["mug:pick"]["criteria"])
    assert options == [fb.option_name(look.positions), fb.option_name(truth)]


def test_pick_is_not_asked_when_the_look_leaves_one_box(desk):
    stub = desk_stub()
    found = fb.find_boxes(stub, desk, {"mug": "the red mug"}, pick=True)["mug"]
    assert found.positions == on_grid(DESK["mug"], 960, 640)
    assert found.pick_score is None
    assert len(stub.requests) == 1


def test_pick_options_are_the_own_box_then_the_likeliest_others():
    two = {s: list(spread({200: 0.5, 600: 0.4}).values()) for s in fb.SIDES}
    own = fb.own_box(two)
    options = fb.pick_options(two, own)
    assert own == (200, 200, 600, 600)
    assert options[0] == own and len(set(options)) == len(options)
    assert all(ymax > ymin and xmax > xmin for ymin, xmin, ymax, xmax in options)
    # Each axis keeps one pair of its two peaks with low < high, and that is the own box.
    assert options == [own]

    wide = {s: list(spread({100 if "min" in s else 500: 0.5, 300 if "min" in s else 900: 0.4}).values()) for s in fb.SIDES}  # fmt: skip
    options = fb.pick_options(wide, fb.own_box(wide))
    assert len(options) == 16 and options[0] == (100, 100, 500, 500)
    assert options[-1] == (300, 300, 900, 900)  # the least likely combination comes last


def test_boxes_are_in_pixels_of_the_upright_image():
    sideways = Image.new("RGB", (200, 100), "white")
    exif = sideways.getexif()
    exif[0x0112] = 6  # the camera was held on its side: upright is 100 wide and 200 tall
    buffer = io.BytesIO()
    sideways.save(buffer, format="JPEG", exif=exif)
    stub = StubDecider({"all": (0, 0, 1000, 1000)})
    found = fb.find_boxes(stub, Image.open(buffer), {"all": "the whole image"})["all"]
    assert found.box == (0.0, 0.0, 100.0, 200.0)
    sent = decode_image(stub.requests[0]["images"][0])
    assert (sent.width, sent.height) == resized_size(100, 200) == (528, 1104)


def test_same_inputs_same_requests(desk):
    def run() -> list[dict[str, Any]]:
        stub = desk_stub(mug_xmax=900)
        fb.find_boxes(stub, desk, {"mug": "the red mug", "laptop": "the laptop"}, pick=True)
        return stub.requests

    assert run() == run()


def test_command_line_prints_results_and_draws(monkeypatch, capsys, tmp_path):
    class Live(StubDecider):
        def __init__(self) -> None:
            super().__init__({name: on_grid(box, 960, 640) for name, box in DESK.items()})
            self.exchanges: list[tuple[dict[str, Any], dict[str, Any]]] = []

        def ask(self, image, questions):
            answers = super().ask(image, questions)
            self.exchanges.append((self.requests[-1], {"answers": answers}))
            return answers

    monkeypatch.setattr(fb, "HttpDecider", Live)
    out = tmp_path / "boxes.png"
    assert fb.main(["--show-requests", "--draw", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "<base64 JPEG, " in printed and "--- response 1 ---" in printed
    results = json.loads(printed[printed.index('{\n  "mug"') :])
    assert results["laptop"]["box"] is None
    assert results["clock"]["positions"] == list(on_grid(DESK["clock"], 960, 640))
    with Image.open(out) as drawn:
        assert drawn.size == (960, 640)
