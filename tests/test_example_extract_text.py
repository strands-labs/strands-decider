"""Offline tests for examples/extract_text_with_choices, against a deterministic stub.

The stub answers the way a model that knows the right line and value would, and checks every
request against the server's own schema, so these tests pin the candidate rules, the offsets
and the request shape without a model.
"""

from __future__ import annotations

import json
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
            line_text, value = self.targets.get(field, ("\0", "\0"))
            criteria = question["criteria"]
            if kind == "line":
                winners = [o for o, text in criteria.items() if line_text in text]
            else:
                winners = [o for o, text in criteria.items() if ex.normalize(text) == value]
            answers[key] = {"type": "choice", "probabilities": self._share(list(criteria), winners)}
        return answers

    def kinds(self) -> list[set[str]]:
        """The kinds of question in each request, in order."""
        return [{key.split(":")[1] for key in r["questions"]} for r in self.requests]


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


def test_one_line_document_asks_no_line_question():
    stub = StubDecider({"n": ("Invoice number", "INV-7")})
    result = ex.extract(stub, "Invoice number: INV-7", {"n": "number"})
    assert result["n"].span is not None
    assert result["n"].span.text == "INV-7"
    assert stub.kinds() == [{"present"}, {"span"}]


def test_substring_request_reads_only_the_line_and_its_neighbors():
    stub = StubDecider({"date": ("Invoice date", "14 March 2026")})
    ex.extract(stub, INVOICE, {"date": "invoice date"})
    assert stub.requests[-1]["state"] == (
        "Document excerpt (the marked line is between >>> and <<<):\n"
        "Invoice number: INV-2026-0042\n"
        ">>> Invoice date: 14 March 2026 <<<\n"
        "Item                          Qty    Amount"
    )
    criteria = stub.requests[-1]["questions"]["date:span:0"]["criteria"]
    assert list(criteria) == [f"o{i}" for i in range(len(criteria))]  # and no "none" option
    lines = ex.split_lines("Alpha one.\nBeta two.")
    assert ex.excerpt(lines, 0).endswith("\n\n>>> Alpha one. <<<\nBeta two.")
    assert ex.excerpt(lines, 1).endswith("\nAlpha one.\n>>> Beta two. <<<\n")


def test_whole_line_is_a_candidate():
    sentence = "Payment is due within 30 days of the invoice date"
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
    lines = stub.requests[1]["questions"]["vendor:line:0"]["criteria"]
    assert "Northwind Paper Supply" in lines.values()
    assert not any("  " in text for text in lines.values())
    span = stub.requests[-1]["questions"]["vendor:span:0"]
    assert span["instructions"].endswith("It appears in this line: Northwind Paper Supply")
    # Substring options go as the document has them. The server collapses their whitespace.
    assert "Northwind  Paper   Supply" in span["criteria"].values()


def test_fields_on_several_lines_share_one_substring_request():
    document = "Invoice INV-7 dated 14 March 2026\nTotal due: $5.00\n"
    targets = {
        "number": ("Invoice INV-7", "INV-7"),
        "total": ("Total due", "$5.00"),
        "date": ("Invoice INV-7", "14 March 2026"),
    }
    stub = StubDecider(targets)
    results = ex.extract(stub, document, {"number": "number", "total": "total", "date": "date"})
    assert {name: r.span.text for name, r in results.items() if r.span} == {
        name: value for name, (_, value) in targets.items()
    }
    assert stub.kinds() == [{"present"}, {"line"}, {"span"}]
    request = stub.requests[2]
    # Each chosen line once, in document order, as the excerpt a one-line request reads.
    assert request["state"] == (
        "Document excerpts (in each, the marked line is between >>> and <<<):\n\n"
        "Excerpt 1:\n"
        "Document excerpt (the marked line is between >>> and <<<):\n\n"
        ">>> Invoice INV-7 dated 14 March 2026 <<<\nTotal due: $5.00\n\n"
        "Excerpt 2:\n"
        "Document excerpt (the marked line is between >>> and <<<):\n"
        "Invoice INV-7 dated 14 March 2026\n>>> Total due: $5.00 <<<\n"
    )
    # The questions keep the order of the fields, and each quotes its own chosen line.
    quoted = [
        (key, q["instructions"].split("It appears in this line: ")[1])
        for key, q in request["questions"].items()
    ]
    assert quoted == [
        ("number:span:0", "Invoice INV-7 dated 14 March 2026"),
        ("total:span:0", "Total due: $5.00"),
        ("date:span:0", "Invoice INV-7 dated 14 March 2026"),
    ]


def test_one_chosen_line_is_asked_as_for_one_line():
    document = "Invoice INV-7 dated 14 March 2026\nTotal\n"
    fields = {"number": "invoice number", "label": "label", "date": "invoice date"}
    stub = StubDecider(
        {
            "number": ("Invoice INV-7", "INV-7"),
            "label": ("Total", "Total"),  # its line has one candidate, so it is not asked
            "date": ("Invoice INV-7", "14 March 2026"),
        }
    )
    results = ex.extract(stub, document, fields)
    assert [r.span.text for r in results.values() if r.span] == ["INV-7", "Total", "14 March 2026"]
    lines = ex.split_lines(document)
    spans = ex.span_candidates(document, lines[0])
    assert stub.kinds() == [{"present"}, {"line"}, {"span"}]
    assert json.dumps(stub.requests[2]) == json.dumps(
        {
            "state": ex.excerpt(lines, 0),
            "questions": {
                "number:span:0": ex.span_question("invoice number", lines[0], spans),
                "date:span:0": ex.span_question("invoice date", lines[0], spans),
            },
        }
    )


def test_a_long_line_in_groups_shares_its_rounds_with_another_line():
    words = " ".join(f"w{i}" for i in range(40))
    document = f"Total due: $5.00\nReference code: ZX-91 {words}\n"
    stub = StubDecider({"code": ("Reference code", "ZX-91"), "total": ("Total due", "$5.00")})
    results = ex.extract(stub, document, {"code": "reference code", "total": "total amount due"})
    assert {name: r.span.text for name, r in results.items() if r.span} == {
        "code": "ZX-91",
        "total": "$5.00",
    }
    lines = ex.split_lines(document)
    count = len(ex.groups(ex.span_candidates(document, lines[1])))
    assert count > 1
    first, final = stub.requests[2:]
    assert [list(r["questions"]) for r in (first, final)] == [
        [*(f"code:span:{g}" for g in range(count)), "total:span:0"],
        ["code:span:0"],
    ]
    assert len(final["questions"]["code:span:0"]["criteria"]) == 2 * count
    body = f"Excerpt 1:\n{ex.excerpt(lines, 0)}\n\nExcerpt 2:\n{ex.excerpt(lines, 1)}"
    assert first["state"] == final["state"] == ex.EXCERPTS.format(body=body)


def test_long_line_candidates_are_asked_in_groups_then_a_final_round():
    line_words = [f"w{i}" for i in range(40)]
    document = "Header\nReference code: ZX-91 " + " ".join(line_words) + "\n"
    stub = StubDecider({"code": ("Reference code", "ZX-91")})
    result = ex.extract(stub, document, {"code": "reference code"})["code"]
    assert result.span is not None
    assert result.span.text == "ZX-91"

    line = ex.split_lines(document)[1]
    spans = ex.span_candidates(document, line)
    assert len(spans) > MAX_CHOICE_OPTIONS
    assert spans[0] == ex.Span(line.start, line.end, line.text)
    assert len({(s.start, s.end) for s in spans}) == len(spans)
    first, final = (list(r["questions"].values()) for r in stub.requests[2:])
    assert [len(q["criteria"]) for q in first] == [len(g) for g in ex.groups(spans)]
    assert len(final) == 1
    assert len(final[0]["criteria"]) == 2 * len(first)


@pytest.mark.parametrize(("bracketed", "sizes"), [(8, [[255]]), (9, [[128, 128], [4]])])
def test_the_option_limit_itself_needs_no_final_round(bracketed, sizes):
    # 26 words give 247 candidates, and each bracketed word adds its inside.
    document = " ".join(f"(w{i})" if i < bracketed else f"w{i}" for i in range(26))
    assert len(ex.span_candidates(document, ex.split_lines(document)[0])) == 247 + bracketed
    stub = StubDecider({"x": ("w0", "w20")})
    result = ex.extract(stub, document, {"x": "a word"})["x"]
    assert result.span is not None
    assert result.span.text == "w20"
    assert [
        [len(q["criteria"]) for q in r["questions"].values()] for r in stub.requests[1:]
    ] == sizes


def test_a_line_of_many_groups_asks_them_in_one_request():
    document = " ".join(f"w{i}" for i in range(180))
    count = len(ex.groups(ex.span_candidates(document, ex.split_lines(document)[0])))
    assert count == 9
    stub = StubDecider({"x": ("w0", "w100")})
    result = ex.extract(stub, document, {"x": "a word"})["x"]
    assert result.span is not None
    assert result.span.text == "w100"
    sizes = [len(r["questions"]) for r in stub.requests[1:]]
    assert sizes == [count, 1]


def test_ties_in_the_final_round_go_to_the_candidate_built_first():
    document = "Reference " + " ".join(f"w{i}" for i in range(40))
    stub = StubDecider({"x": ("Reference", "\0")})  # no option matches, so every score is equal
    result = ex.extract(stub, document, {"x": "anything"})["x"]
    assert result.span == ex.span_candidates(document, ex.split_lines(document)[0])[0]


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
        (2, "second line"),
        (3, "third"),
    ]
    for line in lines:
        assert document[line.start : line.end] == line.text


def test_lines_split_at_sentence_ends():
    document = 'The fee is $5. It is due on 4 June; Late fees apply. "Paid" means paid.\nNext'
    lines = ex.split_lines(document)
    assert [line.text for line in lines] == [
        "The fee is $5.",
        "It is due on 4 June;",
        "Late fees apply.",
        '"Paid" means paid.',
        "Next",
    ]
    for line in lines:
        assert document[line.start : line.end] == line.text
    for document in ["Pay 3.5 kg, i.e. half.", "Due in 30 days. see clause 4", "one\rtwo\x0cthree"]:
        assert len(ex.split_lines(document)) == 1


def test_lines_are_not_cut_after_an_abbreviation_or_an_initial():
    for document in ["Invoice No. 4471 is due.", "Paid to U.S. Bank.", "Michael A. Lynch signed."]:
        assert [line.text for line in ex.split_lines(document)] == [document]
    lines = ex.split_lines("Mr. Smith signed. Mrs. Jones paid.")
    assert [line.text for line in lines] == ["Mr. Smith signed.", "Mrs. Jones paid."]
    document = "Invoice No. 4471 is due."
    stub = StubDecider({"number": ("Invoice No", "4471")})
    result = ex.extract(stub, document, {"number": "invoice number"})["number"]
    assert result.span == ex.Span(document.index("4471"), document.index("4471") + 4, "4471")


def test_words_trim_punctuation_but_keep_it_inside_runs():
    document = "Date: (14 March, 2026)."
    line = ex.split_lines(document)[0]
    texts = [s.text for s in ex.span_candidates(document, line)]
    assert "14 March, 2026" in texts


def test_candidates_keep_paired_brackets_and_trim_the_rest():
    texts = [s.text for s in ex.span_candidates(*_one_line("Call (212) 555-0100 now."))]
    assert "(212) 555-0100" in texts
    assert "212" in texts  # the inside of a span that is one bracketed group
    assert "now" in texts
    texts = [s.text for s in ex.span_candidates(*_one_line('the Company (the "Buyer")'))]
    assert texts[:2] == ['the Company (the "Buyer")', "the Company"]  # without the group


def test_a_leading_minus_stays_before_a_digit_or_a_currency_sign():
    for document, value in [
        ("Discount: -$120.00", "-$120.00"),
        ("Balance -1,234.56 due", "-1,234.56"),
        ("Refund \u2013$5.00", "\u2013$5.00"),
    ]:
        texts = [s.text for s in ex.span_candidates(*_one_line(document))]
        assert value in texts
        assert value[1:] not in texts  # offered with its sign only
    texts = [s.text for s in ex.span_candidates(*_one_line("Item - Widget"))]
    assert texts == ["Item - Widget", "Item", "Widget"]


def test_candidates_are_clause_pieces_and_runs_of_up_to_twelve_words():
    document = "Governing law: the laws of the State of New York, without regard to conflicts"
    texts = [s.text for s in ex.span_candidates(*_one_line(document))]
    assert texts[1:3] == ["the laws of the State of New York", "without regard to conflicts"]
    runs = [t.lower().split() for t in texts[3:]]
    assert not any(run[0] in ex.STOPWORDS or run[-1] in ex.STOPWORDS for run in runs)
    assert "Governing law" in texts  # two words, so a run of words and not a clause piece
    document = " ".join(f"w{i}" for i in range(14))
    runs = [s.text.split() for s in ex.span_candidates(*_one_line(document))[1:]]
    assert max(len(run) for run in runs) == ex.MAX_NGRAM


def _one_line(document: str) -> tuple[str, ex.Line]:
    return document, ex.split_lines(document)[0]


def test_offsets_point_into_a_file_with_windows_line_ends(tmp_path, monkeypatch, capsys):
    path = tmp_path / "invoice.txt"
    path.write_bytes("Invoice No. 4471\r\nBill to: Zoë\r\nTotal due: $120.00\r\n".encode())
    stub = StubDecider({"total": ("Total due", "$120.00")})
    monkeypatch.setattr(ex, "HttpDecider", lambda: stub)
    assert ex.main([str(path), "--fields", '{"total": "total due"}']) == 0
    span = json.loads(capsys.readouterr().out)["total"]["span"]
    assert path.read_bytes().decode()[span["start"] : span["end"]] == "$120.00"


def test_groups_never_leave_a_single_option():
    assert [len(g) for g in ex.groups(list(range(256)))] == [128, 128]
    assert [len(g) for g in ex.groups(list(range(600)))] == [200, 200, 200]
    assert [len(g) for g in ex.groups(list(range(5)))] == [5]


def test_empty_document_returns_empty_results():
    stub = StubDecider({})
    assert ex.extract(stub, "\n  \n", {"x": "anything"})["x"].span is None
    assert stub.requests == []
