"""Offline tests for examples/extract_text_with_choices, against a deterministic stub.

The stub answers the way a model that knows the right line and value would, and checks every
request against the server's own schema, so these tests pin the candidate rules, the offsets
and the request shape without a model.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from examples.extract_text_with_choices import extract as ex
from strands_decider.schema import MAX_CHOICE_OPTIONS, SystemOneRequest


class StubDecider:
    """`targets` maps a field to (text its line contains, its exact value, normalized)."""

    def __init__(self, targets: Mapping[str, tuple[str, str]]) -> None:
        self.targets = targets
        self.requests: list[dict[str, Any]] = []

    @staticmethod
    def _share(options: list[str], winners: list[str]) -> dict[str, float]:
        if not winners:
            return {o: 1 / len(options) for o in options}
        rest = len(options) - len(winners)
        return {
            o: (0.9 / len(winners) if o in winners else 0.1 / rest) if rest else 1 / len(winners)
            for o in options
        }

    def ask(
        self, state: str, questions: Mapping[str, dict[str, Any]]
    ) -> Mapping[str, dict[str, Any]]:
        request = {"state": state, "questions": dict(questions)}
        SystemOneRequest.model_validate(request)
        self.requests.append(request)
        answers: dict[str, dict[str, Any]] = {}
        for key, question in questions.items():
            field, kind = key.split(":")[:2]
            if kind == "present":
                answers[key] = {"type": "noul", "noul": 0.9 if field in self.targets else 0.1}
                continue
            line_text, value = self.targets[field]
            criteria = question["criteria"]
            if kind == "line":
                winners = [o for o, text in criteria.items() if line_text in text]
            else:
                winners = [o for o, text in criteria.items() if text == value]
            answers[key] = {"type": "choice", "probabilities": self._share(list(criteria), winners)}
        return answers


INVOICE = ex.SAMPLE.read_text()


def test_option_limit_matches_the_server():
    assert ex.MAX_OPTIONS == MAX_CHOICE_OPTIONS


def test_one_exact_match():
    stub = StubDecider({"invoice_number": ("Invoice number", "INV-2026-0042")})
    result = ex.extract(stub, INVOICE, {"invoice_number": "invoice number"})["invoice_number"]
    assert result.span is not None
    assert result.span.text == "INV-2026-0042"
    assert INVOICE[result.span.start : result.span.end] == "INV-2026-0042"
    assert result.span.start == INVOICE.index("INV-2026-0042")
    assert len(stub.requests) == 3


def test_whole_line_is_a_candidate():
    sentence = "Payment is due within 30 days of the invoice date."
    stub = StubDecider({"terms": ("Payment is due", sentence)})
    result = ex.extract(stub, INVOICE, {"terms": "payment terms sentence"})["terms"]
    assert result.span == ex.Span(
        INVOICE.index(sentence), INVOICE.index(sentence) + len(sentence), sentence
    )


def test_absent_field_is_empty_and_asks_nothing_more():
    stub = StubDecider({})
    result = ex.extract(stub, INVOICE, {"po": "purchase order number"})["po"]
    assert result.span is None
    assert result.present == pytest.approx(0.1)
    assert len(stub.requests) == 1


def test_absent_and_present_fields_together():
    stub = StubDecider({"date": ("Invoice date", "14 March 2026")})
    results = ex.extract(stub, INVOICE, {"date": "invoice date", "po": "purchase order number"})
    assert results["po"].span is None
    assert results["date"].span is not None
    assert results["date"].span.text == "14 March 2026"
    asked = {key for request in stub.requests for key in request["questions"]}
    assert not any(key.startswith("po:") and not key.endswith(":present") for key in asked)


def test_repeated_text_gets_the_offset_of_the_chosen_line():
    stub = StubDecider({"total": ("Total due", "$1,200.00")})
    result = ex.extract(stub, INVOICE, {"total": "total amount due"})["total"]
    assert result.span is not None
    assert result.span.text == "$1,200.00"
    total_line = INVOICE.index("Total due:")
    assert result.span.start == INVOICE.index("$1,200.00", total_line)
    assert result.span.start != INVOICE.index("$1,200.00")


def test_whitespace_is_normalized_for_the_model_but_offsets_are_not():
    stub = StubDecider({"vendor": ("Northwind", "Northwind Paper Supply")})
    result = ex.extract(stub, INVOICE, {"vendor": "vendor name"})["vendor"]
    assert result.span is not None
    assert result.span.text == "Northwind  Paper   Supply"
    assert INVOICE[result.span.start : result.span.end] == result.span.text
    criteria = stub.requests[-1]["questions"]["vendor:span"]["criteria"]
    assert "Northwind Paper Supply" in criteria.values()
    assert not any("  " in text for text in criteria.values())


def test_long_line_candidates_stay_within_the_option_limit():
    line_words = [f"w{i}" for i in range(40)]
    document = "Header\nReference code: ZX-91 " + " ".join(line_words) + "\n"
    stub = StubDecider({"code": ("Reference code", "ZX-91")})
    result = ex.extract(stub, document, {"code": "reference code"})["code"]
    assert result.span is not None
    assert result.span.text == "ZX-91"

    line = ex.split_lines(document)[1]
    spans = ex.span_candidates(document, line)
    assert len(spans) == MAX_CHOICE_OPTIONS
    assert spans[0] == ex.Span(line.start, line.end, line.text)
    lengths = [len(s.text.split()) for s in spans[1:]]
    assert lengths == sorted(lengths)
    assert len({(s.start, s.end) for s in spans}) == len(spans)
    for request in stub.requests:
        for question in request["questions"].values():
            assert len(question.get("criteria") or {}) <= MAX_CHOICE_OPTIONS


def test_long_document_is_ranked_in_rounds():
    filler = [f"Note {i}: nothing to see here." for i in range(600)]
    filler.insert(437, "Invoice number: INV-7")
    document = "\n".join(filler) + "\n"
    stub = StubDecider({"number": ("Invoice number", "INV-7")})
    result = ex.extract(stub, document, {"number": "invoice number"})["number"]
    assert result.span is not None
    assert result.span.start == document.index("INV-7")
    line_requests = [r for r in stub.requests if any(":line:" in k for k in r["questions"])]
    assert len(line_requests) == 2  # 601 lines -> 3 groups of about 200, then a final of 3
    for request in line_requests:
        for question in request["questions"].values():
            assert 2 <= len(question["criteria"]) <= MAX_CHOICE_OPTIONS


def test_ties_go_to_the_earliest_option():
    document = "Total due: $5.00\nTotal due: $5.00\n"
    stub = StubDecider({"total": ("Total due", "$5.00")})
    result = ex.extract(stub, document, {"total": "total amount due"})["total"]
    assert result.span is not None
    assert result.span.start == document.index("$5.00")
    assert ex.pick({"probabilities": {"a": 0.4, "b": 0.4, "c": 0.2}}, ["a", "b", "c"]) == (0, 0.4)
    assert ex.pick({"probabilities": {"a": 0.4, "b": 0.4, "c": 0.2}}, ["b", "a", "c"]) == (0, 0.4)


def test_same_inputs_same_requests():
    def run() -> list[dict[str, Any]]:
        stub = StubDecider({"total": ("Total due", "$1,200.00")})
        ex.extract(stub, INVOICE, {"total": "total amount due"})
        return stub.requests

    assert run() == run()


def test_split_lines_keeps_absolute_offsets():
    document = "  first  \n\n\tsecond line\r\nthird"
    lines = ex.split_lines(document)
    assert [(line.number, line.text) for line in lines] == [
        (1, "first"),
        (3, "second line"),
        (4, "third"),
    ]
    for line in lines:
        assert document[line.start : line.end] == line.text


def test_words_trim_punctuation_but_keep_it_inside_runs():
    document = "Date: (14 March, 2026)."
    line = ex.split_lines(document)[0]
    assert [w.text for w in ex.words(line)] == ["Date", "14", "March", "2026"]
    texts = [s.text for s in ex.span_candidates(document, line)]
    assert "14 March, 2026" in texts


def test_groups_never_leave_a_single_option():
    assert [len(g) for g in ex.groups(list(range(256)))] == [128, 128]
    assert [len(g) for g in ex.groups(list(range(600)))] == [200, 200, 200]
    assert [len(g) for g in ex.groups(list(range(5)))] == [5]


def test_empty_document_returns_empty_results():
    stub = StubDecider({})
    assert ex.extract(stub, "\n  \n", {"x": "anything"})["x"].span is None
    assert stub.requests == []
