"""Offline tests for examples/ocr_page_field_boxes, against a deterministic stub.

The stub answers the way a model that knows where each value is would, and checks every request
against the server's own request model, so these tests pin the questions, the candidates and how
a result is read from the answers, without a model.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from PIL import Image, ImageChops

from examples.ocr_page_field_boxes import find_fields as ff
from examples.ocr_page_field_boxes import make_sample
from strands_decider.core import Request, decode_image
from strands_decider.schema import MAX_CHOICE_OPTIONS


def shares(options: Mapping[str, str], right: str | None) -> dict[str, float]:
    """A `choice` answer: 0.8 for the option that reads `right`, the rest shared evenly.

    An even split when no option reads `right`.
    """
    if right not in options.values():
        return dict.fromkeys(options, 1 / len(options))
    return {o: 0.8 if text == right else 0.2 / (len(options) - 1) for o, text in options.items()}


class StubDecider:
    """`values` maps a field name to where its value is: the OCR line, as `ff.listed` shows it,
    and the value's text. A field that is not in `values` is not on the page."""

    def __init__(self, values: Mapping[str, tuple[str, str]]) -> None:
        self.values = values
        self.requests: list[dict[str, Any]] = []

    def ask(
        self, state: str, questions: Mapping[str, dict[str, Any]], image: str | None = None
    ) -> Mapping[str, dict[str, Any]]:
        request: dict[str, Any] = {"state": state, "questions": dict(questions)}
        if image is not None:
            request["images"] = [image]
        Request.model_validate(request)
        self.requests.append(request)
        answers: dict[str, dict[str, Any]] = {}
        for key, question in questions.items():
            name, kind = key.split(":")[:2]
            if kind == "present":
                answers[key] = {"type": "noul", "noul": 0.9 if name in self.values else 0.1}
            else:
                right = self.values.get(name, (None, None))[kind == "part"]
                share = shares(question["criteria"], right)
                answers[key] = {"type": "choice", "probabilities": share}
        return answers


@pytest.fixture(scope="module")
def invoice() -> list[ff.Line]:
    return ff.read_page(json.loads(ff.SAMPLE.read_text()))


def line_of(lines: Sequence[ff.Line], text: str, nth: int = 0) -> ff.Line:
    """The line that reads `text`: the first one on the page, or the `nth` after it."""
    return [line for line in lines if line.text == text][nth]


def at(lines: Sequence[ff.Line], text: str, value: str | None = None, nth: int = 0) -> tuple:
    """Where a value is, for the stub: its line as listed, and the value (the whole line if None)."""
    return ff.listed(line_of(lines, text, nth)), value or text


def invoice_stub(lines: Sequence[ff.Line]) -> StubDecider:
    """A model that knows the sample page. The page leaves the purchase order blank."""
    return StubDecider(
        {
            "invoice_date": at(lines, "Invoice date: March 4, 2027", "March 4, 2027"),
            "customer": at(lines, "Harbor Foods LLC"),
            "ship_city": at(lines, "Portland, OR 97214", nth=1),
            "total_due": at(lines, "$1,284.50"),
        }
    )


def words_line(*texts: str) -> ff.Line:
    """A line of the given words, evenly spaced."""
    step = 0.9 / len(texts)
    words = tuple(
        ff.Piece(text, (0.05 + k * step, 0.5, 0.05 + (k + 0.8) * step, 0.52))
        for k, text in enumerate(texts)
    )
    return ff.Line(" ".join(texts), (words[0].box[0], 0.5, words[-1].box[2], 0.52), words)


def test_option_limit_matches_the_package():
    assert ff.MAX_OPTIONS == MAX_CHOICE_OPTIONS


def test_value_in_its_own_ocr_box(invoice):
    stub = StubDecider({"total_due": at(invoice, "$1,284.50")})
    found = ff.find_fields(stub, invoice, {"total_due": "the total amount due"})["total_due"]
    box = (0.8, 0.6073, 0.9094, 0.6236)  # the fixture's box for that line
    assert found == ff.Found("total_due", 0.9, "$1,284.50", box, "$1,284.50", 0.8, None)
    assert len(stub.requests) == 1  # a line of one word has no part to choose


def test_label_and_value_in_one_ocr_box(invoice):
    whole = line_of(invoice, "Invoice date: March 4, 2027")
    stub = StubDecider({"invoice_date": at(invoice, whole.text, "March 4, 2027")})
    found = ff.find_fields(stub, invoice, {"invoice_date": "the invoice date"})["invoice_date"]
    assert (found.text, found.line_text) == ("March 4, 2027", "Invoice date: March 4, 2027")
    assert (found.line_score, found.part_score) == (0.8, 0.8)
    march, day, year = (word.box for word in whole.words[2:])
    assert found.box == (march[0], min(march[1], day[1], year[1]), year[2], max(march[3], day[3], year[3]))  # fmt: skip
    assert whole.box[0] < found.box[0] and found.box[2] == whole.box[2]  # the label is cut off

    offered = list(stub.requests[1]["questions"]["invoice_date:part"]["criteria"].values())
    assert offered[0] == whole.text  # a value that fills its line can stay whole
    assert offered[1:7] == ["Invoice", "date:", "March", "4,", "2027", "Invoice date:"]
    assert len(offered) == 15  # the line, and every shorter run of its five words


def test_absent_field_gets_an_empty_result(invoice):
    stub = StubDecider({})
    fields = {"purchase_order": "the purchase order number"}
    empty = ff.Found("purchase_order", 0.1, None, None)
    assert ff.find_fields(stub, invoice, fields) == {"purchase_order": empty}
    assert len(stub.requests) == 1  # nothing to narrow


def test_present_is_the_policy_knob(invoice):
    fields = {"purchase_order": "the purchase order number"}
    found = ff.find_fields(StubDecider({}), invoice, fields, present=0.05)["purchase_order"]
    assert found.box is not None


def test_duplicate_text_in_different_boxes(invoice):
    text = "Portland, OR 97214"
    stub = StubDecider({"bill": at(invoice, text, nth=0), "ship": at(invoice, text, nth=1)})
    fields = {"bill": "the city the invoice is billed to", "ship": "the city the goods go to"}
    results = ff.find_fields(stub, invoice, fields)
    assert results["bill"].text == results["ship"].text == text
    assert results["bill"].box == line_of(invoice, text, 0).box
    assert results["ship"].box == line_of(invoice, text, 1).box
    assert results["bill"].box != results["ship"].box
    options = stub.requests[0]["questions"]["ship:line:0"]["criteria"].values()
    assert [option for option in options if option.startswith(f'"{text}"')] == [
        '"Portland, OR 97214" at [82, 346, 266, 360]',
        '"Portland, OR 97214" at [588, 346, 772, 360]',
    ]


@pytest.mark.parametrize(
    "box",
    [
        [70, 200, 250, 215],  # pixels
        [0.5, 0.2, 0.4, 0.3],  # the left side is right of the right side
        [0.2, 0.3, 0.4, 0.3],  # no height
        [0.1, 0.2, 1.2, 0.3],  # too far past the page edge to be cut back to it
        [1.001, 0.2, 1.004, 0.3],  # nothing of it is on the page
        [0, 0, True, True],  # a boolean is not a number
        [0.1, 0.2, 0.3],
        [0.1, 0.2, 0.3, float("nan")],
        [0.1, 0.2, 0.3, "0.4"],
        "0.1, 0.2, 0.3, 0.4",
        None,
    ],
)
def test_boxes_must_be_normalized(box):
    with pytest.raises(ValueError, match=r"line 1 \('Total due'\): a box is"):
        ff.read_page({"lines": [{"text": "Total due", "box": box}]})
    words = [{"text": "Total", "box": box}]
    page = {"lines": [{"text": "Total due", "box": [0.1, 0.2, 0.3, 0.4], "words": words}]}
    with pytest.raises(ValueError, match=r"line 1 \('Total due'\), word 'Total': a box is"):
        ff.read_page(page)


def test_a_box_may_touch_the_page_border():
    page = {"lines": [{"text": "x", "box": [0, 0, 1, 1]}]}
    assert ff.read_page(page)[0].box == (0.0, 0.0, 1.0, 1.0)


def test_a_box_a_hair_past_the_page_edge_is_cut_to_the_page():
    words = [{"text": "due", "box": [0.9, 0.1, 1.0004, 0.2]}]
    page = {"lines": [{"text": "due", "box": [-0.0003, 0.1, 1.0004, 0.2], "words": words}]}
    (line,) = ff.read_page(page)  # as OCR engines return for text at the edge
    assert line.box == (0.0, 0.1, 1.0, 0.2) and line.words[0].box == (0.9, 0.1, 1.0, 0.2)
    assert ff.listed(line) == '"due" at [0, 100, 1000, 200]'
    furthest = 1 + ff.OVERSHOOT
    assert ff.checked([0.5, 0.5, furthest, furthest], "x") == (0.5, 0.5, 1.0, 1.0)


def test_ties_go_to_the_earliest(invoice):
    assert ff.pick({"probabilities": {"7": 0.4, "9": 0.4, "8": 0.2}}, ["7", "8", "9"]) == (0, 0.4)
    # A model with no preference at all: the first line in reading order, kept whole.
    stub = StubDecider({"anything": ("no such line", "no such part")})
    found = ff.find_fields(stub, invoice, {"anything": "anything"})["anything"]
    assert (found.text, found.box) == (invoice[0].text, invoice[0].box)
    assert found.line_score == 1 / len(invoice)


def test_lines_are_read_row_by_row_then_left_to_right():
    page = {
        "lines": [
            {"text": "right", "box": [0.6, 0.101, 0.7, 0.12]},
            {"text": "  left ", "box": [0.1, 0.104, 0.2, 0.12]},  # the same row, further left
            {"text": "  ", "box": [0.1, 0.3, 0.2, 0.32]},  # nothing to read
            {"text": "top", "box": [0.5, 0.05, 0.6, 0.06]},
        ]
    }
    lines = ff.read_page(page)
    assert [line.text for line in lines] == ["top", "left", "right"]
    assert ff.page_state(lines).splitlines()[1:] == [
        '[1] "top" at [500, 50, 600, 60]',
        '[2] "left" at [100, 104, 200, 120]',
        '[3] "right" at [600, 101, 700, 120]',
    ]


def test_a_quote_in_the_text_stays_inside_the_quotes():
    line = words_line("He", "said", '"hi"', "C:\\tmp")
    assert ff.listed(line).startswith('"He said \\"hi\\" C:\\\\tmp" at [')
    question = ff.part_question("the greeting", line, ff.parts(line))
    assert question["instructions"].endswith('The line: "He said \\"hi\\" C:\\\\tmp"')
    assert '"hi"' in question["criteria"].values()  # an option is the text itself
    assert ff.listed(ff.Line("Café 5 €", line.box)).startswith('"Café 5 €" at [')


def test_a_row_keeps_its_order_when_its_pieces_differ_in_height(invoice):
    # On the sample "$1,280.00" starts higher than "Subtotal", and "Unit price" than "Qty".
    texts = [line.text for line in invoice]
    assert texts[16:20] == ["Description", "Qty", "Unit price", "Amount"]
    assert texts[32:34] == ["Subtotal", "$1,280.00"]

    label = {"text": "Total", "box": [0.1, 0.556, 0.2, 0.567]}
    value = {"text": "$9.00", "box": [0.6, 0.55, 0.7, 0.566]}  # taller, and it starts higher
    below = {"text": "Paid", "box": [0.1, 0.571, 0.2, 0.585]}  # the next row, close under it
    lines = ff.read_page({"lines": [below, value, label]})
    assert [line.text for line in lines] == ["Total", "$9.00", "Paid"]


def test_a_word_that_is_not_in_its_line_fails_when_the_page_is_read():
    words = [
        {"text": "Total", "box": [0.1, 0.5, 0.2, 0.52]},
        {"text": "du e", "box": [0.21, 0.5, 0.3, 0.52]},  # the line's text writes it "due"
    ]
    page = {
        "lines": [
            {"text": "Paid", "box": [0.1, 0.4, 0.2, 0.42]},
            {"text": "Total due", "box": [0.1, 0.5, 0.3, 0.52], "words": words},
        ]
    }
    with pytest.raises(ValueError, match="line 2: word 'du e' is not in its line 'Total due'"):
        ff.read_page(page)  # before any request, not after the first one


def test_long_page_is_ranked_in_rounds():
    rows = range(1, 601)
    page = {"lines": [{"text": f"item {n}", "box": [0.1, n / 1000, 0.3, (n + 0.5) / 1000]} for n in rows]}  # fmt: skip
    lines = ff.read_page(page)
    stub = StubDecider({"item": (ff.listed(lines[436]), "item 437")})
    image = base64.b64encode(ff.SAMPLE_IMAGE.read_bytes()).decode()
    found = ff.find_fields(stub, lines, {"item": "the item"}, image)["item"]
    assert (found.text, found.line_score, found.part_score) == ("item 437", 0.8, None)

    first, second = stub.requests  # every request passed the server's option limit
    assert list(first["questions"]) == ["item:present", "item:line:0", "item:line:1", "item:line:2"]
    assert [len(first["questions"][f"item:line:{g}"]["criteria"]) for g in range(3)] == [200] * 3
    # The second round is among each group's winner. A group without the value is a tie.
    assert list(second["questions"]) == ["item:line:0"]
    assert list(second["questions"]["item:line:0"]["criteria"]) == ["1", "201", "437"]
    assert second["state"] == first["state"]
    assert first["images"] == second["images"] == [image]  # every line round carries the page


def test_groups_are_even_and_inside_the_limit():
    assert [len(group) for group in ff.groups(range(255))] == [255]
    assert [len(group) for group in ff.groups(range(256))] == [128, 128]
    assert [len(group) for group in ff.groups(range(511))] == [171, 170, 170]
    assert [n for group in ff.groups(range(1000)) for n in group] == list(range(1000))


def test_parts_are_bounded_and_shortest_first():
    line = words_line(*(f"w{n}" for n in range(30)))
    offered = ff.parts(line)
    assert offered[0] == ff.Piece(line.text, line.box)
    assert [piece.text for piece in offered[1:33]] == [*line.text.split(), "w0 w1", "w1 w2"]
    lengths = [len(piece.text.split()) for piece in offered[1:]]
    assert lengths == sorted(lengths) and len(offered) == ff.MAX_OPTIONS
    assert max(lengths) == 10  # the longer runs are the ones left out

    assert len(ff.parts(words_line(*(f"w{n}" for n in range(22))))) == 253  # every run fits
    alone = words_line("Paid")
    assert ff.parts(alone) == [ff.Piece("Paid", alone.box)]  # one word: the line is the only part
    assert len(ff.parts(ff.Line("no words from the OCR", (0.1, 0.5, 0.4, 0.52)))) == 1


def test_a_part_reads_as_it_does_in_its_line():
    texts = ["Total", "due", ":", "$", "5", ".", "00"]  # words cut at letters, digits and symbols
    words = tuple(
        ff.Piece(text, (0.1 + k / 10, 0.5, 0.18 + k / 10, 0.52)) for k, text in enumerate(texts)
    )
    line = ff.Line("Total due: $5.00", (0.1, 0.5, 0.8, 0.52), words)
    offered = {piece.text: piece.box for piece in ff.parts(line)}
    assert offered["$5.00"] == (words[3].box[0], 0.5, words[6].box[2], 0.52)  # its words' union
    assert "Total due:" in offered and "5.00" in offered
    assert not {":", "$", ".", ": $"} & set(offered)  # nothing to read in these runs
    with pytest.raises(ValueError, match="word 'dve' is not in its line 'Total due'"):
        ff.parts(ff.Line("Total due", line.box, (ff.Piece("dve", words[0].box),)))


def test_two_requests_over_the_same_state(invoice):
    stub = invoice_stub(invoice)
    image = base64.b64encode(ff.SAMPLE_IMAGE.read_bytes()).decode()
    results = ff.find_fields(stub, invoice, ff.SAMPLE_FIELDS, image)
    first, second = stub.requests
    assert first["state"] == second["state"] == ff.page_state(invoice)
    names = list(ff.SAMPLE_FIELDS)
    assert list(first["questions"]) == [f"{n}:present" for n in names] + [f"{n}:line:0" for n in names]  # fmt: skip
    # One part question for each field that is present and whose line has more than one word.
    assert list(second["questions"]) == ["invoice_date:part", "customer:part", "ship_city:part"]
    assert {name: found.text for name, found in results.items()} == {
        "invoice_date": "March 4, 2027",
        "customer": "Harbor Foods LLC",
        "ship_city": "Portland, OR 97214",
        "total_due": "$1,284.50",
        "purchase_order": None,
    }

    # The page image goes with the line request and not the part request, and is one the server
    # accepts.
    assert first["images"] == [image] and "images" not in second
    sent = decode_image(image)
    page = json.loads(ff.SAMPLE.read_text())
    assert (sent.format, sent.width, sent.height) == ("PNG", page["width"], page["height"])


def test_a_page_of_one_line_asks_no_line_choice():
    lines = ff.read_page({"lines": [{"text": "Paid", "box": [0.1, 0.1, 0.2, 0.12]}]})
    stub = StubDecider({"status": (ff.listed(lines[0]), "Paid")})
    fields = {"status": "the payment status"}
    found = ff.find_fields(stub, lines, fields)["status"]
    assert [list(request["questions"]) for request in stub.requests] == [["status:present"]]
    assert (found.text, found.line_score, found.part_score) == ("Paid", None, None)
    assert ff.find_fields(stub, [], fields) == {"status": ff.Found("status", 0.0, None, None)}
    assert len(stub.requests) == 1  # a page with no lines asks nothing


def test_question_wording(invoice):
    assert ff.presence_question("the invoice date") == {
        "type": "noul",
        "instructions": "The page shows the invoice date.",
    }
    head, first = ff.page_state(invoice).splitlines()[:2]
    assert head == (
        "Text on the page in reading order, each piece with its box [left, top, right, bottom] "
        "on a 0-1000 page scale:"
    )
    assert first == '[1] "Cascade Supply Co." at [82, 63, 398, 87]'
    assert ff.line_question("the invoice date", list(enumerate(invoice, start=1))[:2]) == {
        "type": "choice",
        "instructions": (
            "Which piece of text on the page is the invoice date? It is the value written or "
            "filled in on the page, never the printed label, question or heading that names the "
            "field."
        ),
        "criteria": {
            "1": '"Cascade Supply Co." at [82, 63, 398, 87]',
            "2": '"INVOICE" at [753, 61, 908, 83]',
        },
    }
    whole = line_of(invoice, "Invoice date: March 4, 2027")
    assert ff.part_question("the invoice date", whole, ff.parts(whole)[:3]) == {
        "type": "choice",
        "instructions": (
            "Which part of this line is the invoice date? It is the value written or filled in, "
            "never the printed label that names the field. Pick the part that gives exactly the "
            'value, no more and no less. The line: "Invoice date: March 4, 2027"'
        ),
        "criteria": {"1": "Invoice date: March 4, 2027", "2": "Invoice", "3": "date:"},
    }


def test_same_inputs_same_requests(invoice):
    def run() -> list[dict[str, Any]]:
        stub = invoice_stub(invoice)
        ff.find_fields(stub, invoice, ff.SAMPLE_FIELDS)
        return stub.requests

    assert run() == run()


def test_command_line_prints_requests_and_results_and_draws(monkeypatch, capsys, tmp_path, invoice):
    class Live(StubDecider):
        def __init__(self) -> None:
            super().__init__(invoice_stub(invoice).values)
            self.exchanges: list[tuple[dict[str, Any], dict[str, Any]]] = []

        def ask(self, state, questions, image=None):
            answers = super().ask(state, questions, image)
            self.exchanges.append((self.requests[-1], {"answers": answers}))
            return answers

    monkeypatch.setattr(ff, "HttpDecider", Live)
    out = tmp_path / "boxes.png"
    assert ff.main(["--show-requests", "--draw", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "<base64 image, " in printed and "--- response 2 ---" in printed
    results = json.loads(printed[printed.index('{\n  "invoice_date"') :])
    assert results["invoice_date"]["text"] == "March 4, 2027"
    assert results["invoice_date"]["line_text"] == "Invoice date: March 4, 2027"
    assert results["purchase_order"] == {
        "field": "purchase_order",
        "present": 0.1,
        "text": None,
        "box": None,
        "line_text": None,
        "line_score": None,
        "part_score": None,
    }
    assert decode_image(base64.b64encode(out.read_bytes()).decode()).width == 850
    with pytest.raises(SystemExit):  # nothing to draw on without the page image
        ff.main([str(ff.SAMPLE), "--draw", str(out)])


def test_a_box_is_drawn_where_it_is_on_the_page(tmp_path):
    box = (0.2, 0.8, 0.4, 0.85)  # 170 to 340 across and 880 to 935 down the 850 x 1100 page
    out = tmp_path / "boxes.png"
    ff.draw(ff.SAMPLE_IMAGE, {"total": ff.Found("total", 0.9, "x", box)}, out)
    left_of_the_name = (0, 0, 345, 1100)  # the name is drawn right of the box
    with Image.open(ff.SAMPLE_IMAGE) as page, Image.open(out) as drawn:
        assert drawn.size == page.size == (850, 1100)
        before = page.convert("RGB").crop(left_of_the_name)
        changed = ImageChops.difference(before, drawn.convert("RGB").crop(left_of_the_name))
    # The outline is 4 pixels outside the box on every side.
    assert changed.getbbox() == pytest.approx((166, 876, 345, 940), abs=1)


@pytest.mark.parametrize("fields", ['["the total due"]', '{"total": 5}', "the total due"])
def test_fields_must_be_a_json_object_of_descriptions(fields, capsys):
    with pytest.raises(SystemExit):
        ff.main(["--fields", fields])
    assert "argument --fields" in capsys.readouterr().err


def test_the_sample_page_can_be_made_again(tmp_path):
    assert make_sample.main([str(tmp_path)]) == 0
    again = json.loads((tmp_path / "sample_page.json").read_text())
    page = json.loads(ff.SAMPLE.read_text())
    assert (again["width"], again["height"]) == (page["width"], page["height"]) == (850, 1100)

    def texts(lines: Sequence[Mapping[str, Any]]) -> list[tuple[str, list[str]]]:
        return [(line["text"], [word["text"] for word in line["words"]]) for line in lines]

    assert texts(again["lines"]) == texts(page["lines"])
    # The boxes follow the font's metrics, which the test leaves to Pillow: they only have to
    # be boxes the example accepts, in the same reading order.
    assert [line.text for line in ff.read_page(again)] == [line.text for line in ff.read_page(page)]
    with Image.open(tmp_path / "sample_page.png") as drawn:
        assert drawn.size == (850, 1100)
