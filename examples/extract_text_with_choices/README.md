# Exact text spans with `noul` and `choice`

Pull field values out of a document as exact substrings with character offsets, using only the
existing question types. The model never writes the value. It picks among candidates built from
the document, so whatever comes back is a substring of the source and can be highlighted in
place.

This is candidate selection, not span prediction: the model can only return a span that was
offered as a candidate. If the right value isn't among the candidates, the answer is wrong, and
the scores won't tell you.

**Pinned to:** `strands-decider` 0.4.0 and
[`StrandsAgents/strands-decider-E2B-gemma4-v2-2611`](https://huggingface.co/StrandsAgents/strands-decider-E2B-gemma4-v2-2611)
at revision `eca68159a790d1e7ff93559d166dc3fbe24d5975`.

## Run it

Offline, against a deterministic stub (no model, no network):

```bash
pip install -e ".[dev]"
pytest -q tests/test_example_extract_text.py
```

Live, against a local server:

```bash
pip install strands-decider==0.4.0
strands-decider serve StrandsAgents/strands-decider-E2B-gemma4-v2-2611 \
  --revision eca68159a790d1e7ff93559d166dc3fbe24d5975 --port 8099

python examples/extract_text_with_choices/extract.py --show-requests
```

With no arguments it reads [`sample_invoice.txt`](sample_invoice.txt), a synthetic invoice, and
asks for five fields. Pass your own document and fields:

```bash
python examples/extract_text_with_choices/extract.py contract.txt \
  --fields '{"payment_clause": "clause that says when payment is due"}'
```

`STRANDS_DECIDER_URL` overrides the endpoint (default `http://127.0.0.1:8099`). The example
needs nothing beyond the standard library.

## How it works

Three requests per document, each one batch of questions over one `state`. The first two read
the whole document. The three-request design comes from
[@pauldebanshu19](https://github.com/pauldebanshu19) in
[#196](https://github.com/strands-agents/strands-decider/pull/196).

1. **Is it there?** One `noul` per field. A score below `PRESENT` (0.5) ends that field with an
   empty result, and nothing more is asked about it.
2. **Which line?** One `choice` per present field, one option per line.
3. **Which substring?** One `choice` per present field, one option per candidate substring of
   the chosen line, with no "none" option. Its `state` is only the chosen line, marked, with the
   line before and the line after it. When the fields chose several lines, the `state` holds the
   excerpt of each, numbered in document order, and each question quotes its own line, so all the
   fields share one request.

Ties go to the earliest option offered, and in the final round of a long line to the candidate
built first. The example reads `probabilities` and applies that rule itself, rather than relying
on the server's `choice`.

### Candidate rules

- **Lines.** The document split on newlines, and each line again at every `.`, `!`, `?` or `;`
  that is followed by whitespace and then a capital letter or a digit, optionally after an
  opening quote or bracket. A line is not cut after a single letter, such as the initial in
  `Michael A. Lynch`, or after one of the abbreviations in `ABBREVIATIONS` (`Mr.`, `No.`, `U.S.`
  and a few more), so `Invoice No. 4471 is due.` stays one line. Each piece is trimmed of
  surrounding whitespace, and blank pieces are dropped. A `choice` takes at most 255 options,
  so a longer document is ranked in rounds: the lines are split into the fewest groups of at
  most 255, sizes as even as possible, a winner is picked from each group, and the winners go
  through the same step until one line is left. 601 lines take two line requests: three groups
  of about 200, then a final of three.
- **Substrings.** The candidates are the whole line, its clause pieces (the line cut at each `,`,
  `;` or `:` followed by whitespace, keeping the pieces of three words or more), and every run of
  up to 12 words that neither starts nor ends with a stopword such as "the" or "of". Each is
  trimmed of edge punctuation, except a bracket whose pair is inside it, so `(212) 555-0100`
  stays whole. A leading `-` or `–` also stays when a digit or a currency sign follows it, so
  `-$120.00` and `-1,234.56` keep their sign, and `Item - Widget` still gives `Widget`. A
  candidate that ends with a bracketed group is also offered without the group, and one that is
  a single bracketed group also by its inside. Inner punctuation stays, so `14 March, 2026` is
  one candidate.
- **Long lines.** A line with more than 255 candidates is asked in the fewest even groups of at
  most 255, and the top two of each group go to a final round, so no candidate is left out.

`MAX_NGRAM` in `extract.py` sets the longest run of words, 12 by default. A larger value offers
longer answers and more options per line, so more lines pass 255 options and go through the
groups and final round above.

The model reads each candidate with its whitespace collapsed to single spaces. The returned
`start` and `end` always point into the original document (zero-based, end-exclusive), and
`text` is exactly `document[start:end]`, so `Northwind  Paper   Supply` comes back with its
double spaces even though the model saw `Northwind Paper Supply`.

### Known limits

- A value must sit inside one line. Values that wrap across lines or cross a sentence end are
  never offered. The sentence rule keeps `Mr. Smith` and `No. 5` whole, but it still cuts after
  any other abbreviation followed by a capital or a digit, so `Sept. 5, 2026` is split in two.
  It also leaves a real sentence end uncut when the sentence ends with one of those abbreviations
  or a single letter, as in `paid by Acme Inc. The rest`.
- A run of more than 12 words is offered only when it is the whole line or a clause piece. No
  run starts or ends with a stopword, and edge punctuation is trimmed, so `the Company` comes
  back as `Company` and `Acme Corp.` as `Acme Corp`.
- A value is made of whole words. Part of a word, such as `2026` out of `INV-2026-0042`, is
  never a candidate.
- Two candidates with the same text on one line look identical to the model, and the earliest
  wins.
- The scores are model scores, not calibrated confidence. A `choice` score is the share the
  model gave that option among the options offered. It is not a probability that the option is
  right, and it can be high when every option is wrong.
- `PRESENT` and the question wording were picked by hand. Tune them on your own documents
  before relying on them.

## The exact requests

`extract.py --show-requests` prints every request and raw response. For the sample invoice, the
first request asks one `noul` per field (one shown):

```json
{
  "state": "INVOICE\nNorthwind  Paper   Supply\nInvoice number: INV-2026-0042\n...",
  "questions": {
    "invoice_number:present": {
      "type": "noul",
      "instructions": "Does the document state the invoice number?",
      "criteria": {
        "true": "the document contains the invoice number as written text",
        "false": "the document does not contain the invoice number"
      }
    }
  }
}
```

The second asks which line, with each line keyed by its number among the lines (the first four
of ten shown):

```json
"invoice_number:line:0": {
  "type": "choice",
  "instructions": "Which line of the document contains the invoice number?",
  "criteria": {
    "line 1": "INVOICE",
    "line 2": "Northwind Paper Supply",
    "line 3": "Invoice number: INV-2026-0042",
    "line 4": "Invoice date: 14 March 2026"
  }
}
```

The third asks which substring of the chosen line. For the invoice number asked alone, the
`state` is the chosen line and its neighbors:

```json
{
  "state": "Document excerpt (the marked line is between >>> and <<<):\nNorthwind  Paper   Supply\n>>> Invoice number: INV-2026-0042 <<<\nInvoice date: 14 March 2026",
  "questions": {
    "invoice_number:span:0": {
      "type": "choice",
      "instructions": "Which option is exactly the invoice number, with nothing before or after it? It appears in this line: Invoice number: INV-2026-0042",
      "criteria": {
        "o0": "Invoice number: INV-2026-0042",
        "o1": "Invoice",
        "o2": "Invoice number",
        "o3": "number",
        "o4": "number: INV-2026-0042",
        "o5": "INV-2026-0042"
      }
    }
  }
}
```

The server answers each question under the same key, in the shape of the
[public schema](../../src/strands_decider/schema.py). The numbers below only show the shape;
they were not recorded from a model:

```json
{
  "answers": {
    "invoice_number:span:0": {
      "type": "choice",
      "choice": "o5",
      "probabilities": {"o0": 0.07, "o1": 0.01, "o2": 0.01, "o3": 0.01, "o4": 0.02, "o5": 0.88},
      "confidence": 0.81
    }
  }
}
```

The example turns the answers into one result per field, again with illustrative scores. An
absent field has `"span": null`:

```json
{
  "invoice_number": {
    "field": "invoice_number",
    "present": 0.97,
    "span": {"start": 50, "end": 63, "text": "INV-2026-0042"},
    "line_score": 0.95,
    "span_score": 0.88
  },
  "purchase_order": {
    "field": "purchase_order",
    "present": 0.04,
    "span": null,
    "line_score": null,
    "span_score": null
  }
}
```

`line_score` is `null` when the document has a single line, and `span_score` is `null` when the
line has a single candidate: there was nothing to choose between.
