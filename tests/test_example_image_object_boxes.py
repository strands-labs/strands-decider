"""Offline tests for examples/image_object_boxes, against a deterministic stub.

The stub answers the way a model that knows each object's box would, and checks every request
against the server's own request model and image checks, so these tests pin the questions, the
image that is sent and how a box is read from the answers, without a model.
"""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Mapping
from typing import Any

import pytest
from PIL import Image, ImageChops, ImageStat
from PIL.JpegImagePlugin import get_sampling

from examples.image_object_boxes import find_boxes as fb
from examples.image_object_boxes import make_sample
from strands_decider.core import Request, decode_image, resized_size
from strands_decider.core.images import MAX_SOFT_TOKENS, PATCH_SIZE, POOLING_KERNEL_SIZE

# The sample's objects as (left, top, right, bottom) in pixels of the 960 x 640 drawing.
DESK = {name: make_sample.BOXES[name] for name in ("mug", "clock", "plant")}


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
    position, which that side's answer prefers slightly over the right one. An `undecided` stub
    gives every option of a pick the same score."""

    def __init__(
        self,
        objects: Mapping[str, fb.Box],
        decoys: Mapping[tuple[str, str], int] | None = None,
        undecided: bool = False,
    ) -> None:
        self.objects = objects
        self.decoys = decoys or {}
        self.undecided = undecided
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
                if self.undecided:
                    share = dict.fromkeys(options, 1 / len(options))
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


def desk_stub(undecided: bool = False, **decoys: int) -> StubDecider:
    objects = {name: on_grid(box, 960, 640) for name, box in DESK.items()}
    sides = {tuple(key.split("_")): value for key, value in decoys.items()}
    return StubDecider(objects, sides, undecided)


def sent_image(stub: StubDecider, request: int = 0) -> Image.Image:
    """The image a request carried, opened."""
    return Image.open(io.BytesIO(base64.b64decode(stub.requests[request]["images"][0])))


def test_sizes_match_the_package():
    assert fb.SOFT_TOKEN == PATCH_SIZE * POOLING_KERNEL_SIZE
    assert fb.MAX_SOFT_TOKENS == MAX_SOFT_TOKENS
    sizes = [(w, h) for w in (1, 31, 640, 960, 1280, 4032) for h in (1, 47, 480, 640, 3024)]
    for width, height in [*sizes, (20000, 3), (3, 20000)]:
        assert fb.server_size(width, height) == resized_size(width, height)


def test_a_large_image_goes_out_at_a_size_the_server_keeps(desk):
    stub = desk_stub()
    fb.find_boxes(stub, desk, {"mug": "the red mug"})
    sent = decode_image(stub.requests[0]["images"][0])
    assert (sent.format, sent.width, sent.height) == ("JPEG", 960, 624)
    assert resized_size(sent.width, sent.height) == (sent.width, sent.height)
    assert sent.tokens <= MAX_SOFT_TOKENS
    assert get_sampling(sent_image(stub)) == 0  # 4:4:4, the color is not subsampled

    # One call of `server_size` is not always enough: the server would resize this one again.
    assert fb.server_size(1000, 2000) == (528, 1104) != resized_size(528, 1104)
    assert fb.sent_size(1000, 2000) == (528, 1152)
    tall = decode_image(fb.encode(Image.new("RGB", (1000, 2000), "white")))
    assert (tall.format, tall.width, tall.height) == ("JPEG", 528, 1152)
    for width in range(100, 4100, 97):
        for height in range(100, 4100, 89):
            size, server = fb.sent_size(width, height), resized_size(width, height)
            if size == (width, height):  # the server would only enlarge it
                assert width <= server[0] and height <= server[1]
            else:
                assert resized_size(*size) == size


def test_a_small_image_goes_out_as_it_is():
    small = Image.effect_mandelbrot((640, 480), (-2, -1.5, 1, 1.5), 60).convert("RGB")
    stub = StubDecider({"all": (0, 0, 1000, 1000)})
    fb.find_boxes(stub, small, {"all": "the whole image"})
    sent = decode_image(stub.requests[0]["images"][0])
    assert (sent.format, sent.width, sent.height) == ("PNG", 640, 480)  # not 912 x 672
    assert sent_image(stub).convert("RGB").tobytes() == small.tobytes()  # pixel for pixel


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


def test_a_quote_in_a_phrase_stays_inside_the_quotes():
    phrase = 'the 24" monitor'
    described = 'the object this phrase describes: "the 24\\" monitor"'
    assert fb.describe(phrase) == described
    questions = (
        fb.presence_question(phrase),
        fb.side_question(phrase, "xmin"),
        fb.pick_question(phrase, [(0, 20, 500, 400), (0, 20, 500, 980)]),
    )
    assert all(described in question["instructions"] for question in questions)
    assert fb.describe("C:\\photos") == 'the object this phrase describes: "C:\\\\photos"'
    assert fb.describe("the café table") == 'the object this phrase describes: "the café table"'


def test_low_side_stays_under_the_high_side():
    low = [0.0, 0.1, 0.0, 0.0, 0.9]
    high = [0.0, 0.0, 0.9, 0.0, 0.1]
    assert fb.best_pair(low, high) == (1, 2)  # 0.9 * 0.9 would put the low side past the high
    assert fb.best_pair([0.5, 0.5, 0.0], [0.0, 0.5, 0.5]) == (0, 1)  # ties: the earliest pair
    assert fb.best_pair([0.0, 0.5, 0.5], [0.0, 0.5, 0.5]) == (1, 2)  # a box always has a size


def test_sides_that_leave_no_box_give_none(desk):
    assert fb.best_pair([0, 0, 0, 0, 1], [1, 0, 0, 0, 0]) is None  # the low side is past the high
    assert fb.best_pair([0.0, 1.0], [0.0, 1.0]) is None  # both sides at one position

    class Crossed(StubDecider):
        """Puts all of ymin on the bottom border and all of ymax on the top border."""

        def ask(
            self, image: str, questions: Mapping[str, dict[str, Any]]
        ) -> Mapping[str, dict[str, Any]]:
            answers = dict(super().ask(image, questions))
            for key, border in (("mug:ymin", "1000"), ("mug:ymax", "0")):
                share = {p: float(p == border) for p in fb.POSITIONS}
                answers[key] = {"type": "choice", "probabilities": share}
            return answers

    stub = Crossed({"mug": on_grid(DESK["mug"], 960, 640)})
    found = fb.find_boxes(stub, desk, {"mug": "the red mug"}, pick=True)["mug"]
    assert found == fb.Found("the red mug", pytest.approx(0.9), None)  # not the top-left corner
    assert len(stub.requests) == 1  # and nothing to pick from


def test_peaks_keep_the_likeliest_positions_that_stand_apart():
    assert fb.peaks([0.0, 0.5, 0.0, 0.0, 0.3, 0.0, 0.2, 0.0]) == [1, 4]  # at most PICK_PEAKS
    assert fb.peaks([0.0, 0.5, 0.0, 0.01, 0.0]) == [1]  # the second is under PICK_FLOOR
    assert fb.peaks([0.3, 0.4, 0.3, 0.0, 0.0]) == [1]  # neighbors are one peak
    assert fb.peaks([0.01, 0.015, 0.01, 0.012]) == [1]  # none over the floor: the likeliest
    # A tie keeps the earlier position, as `best_pair` does, so the pick offers the own box once.
    assert fb.peaks([0.3, 0.3, 0.1, 0.0]) == [0]
    tied = {"ymin": [0.3, 0.3, 0.1, 0.0], "xmin": [0.3, 0.3, 0.1, 0.0]}
    tied |= {"ymax": [0.0, 0.0, 0.5, 0.5], "xmax": [0.0, 0.0, 0.5, 0.5]}
    assert fb.pick_options(tied, fb.own_box(tied)) == [(0, 0, 40, 40)]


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


def test_pick_ties_go_to_the_earliest_option(desk):
    stub = desk_stub(undecided=True, mug_xmax=900)
    found = fb.find_boxes(stub, desk, {"mug": "the red mug"}, pick=True)["mug"]
    options = list(stub.requests[1]["questions"]["mug:pick"]["criteria"])
    assert len(options) == 2 and found.pick_score == 0.5  # two boxes, the same score
    assert fb.option_name(found.positions) == options[0]  # the first one offered wins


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
    assert (sent.width, sent.height) == (100, 200)  # sent upright, with no orientation left
    assert sent_image(stub).getexif().get(0x0112) is None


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


@pytest.mark.parametrize("phrases", ['["the dog"]', '{"dog": 3}', "the dog"])
def test_phrases_must_be_a_json_object_of_phrases(phrases, capsys):
    with pytest.raises(SystemExit):
        fb.main(["--phrases", phrases])
    assert "argument --phrases" in capsys.readouterr().err


def test_the_sample_is_the_drawing_the_script_makes(desk):
    again = make_sample.draw()
    assert again.size == desk.size == (960, 640)
    # Pillow versions can differ by a shade at a shape's edge, so the two are compared loosely.
    assert max(ImageStat.Stat(ImageChops.difference(again, desk)).mean) < 1
