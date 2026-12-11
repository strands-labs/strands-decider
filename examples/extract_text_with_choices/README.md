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

Three requests per document. Each is one batch of questions over the same `state`, the whole
document, so the document is encoded once per request:

1. **Is it there?** One `noul` per field. A score below `PRESENT` (0.5) ends that field with an
   empty result, and nothing more is asked about it.
2. **Which line?** One `choice` per present field, one option per line.
3. **Which substring?** One `choice` per present field, one option per candidate substring of
   the chosen line.

Ties go to the earliest option offered. The example reads `probabilities` and applies that rule
itself, rather than relying on the server's `choice`.

### Candidate rules

- **Lines.** The document split on newlines, each line trimmed of surrounding whitespace, blank
  lines dropped. A `choice` takes at most 255 options, so a longer document is ranked in rounds:
  the lines are split into the fewest groups of at most 255, sizes as even as possible, a winner
  is picked from each group, and the winners go through the same step until one line is left.
  601 lines take two line requests: three groups of about 200, then a final of three.
- **Substrings.** The chosen line is split into words on whitespace, with leading `([{"'` and
  trailing `.,;:!?)]}"'` trimmed from each word. The candidates are the whole line first, then
  every contiguous run of words, shortest first and left to right, until 255 are offered. Inner
  punctuation stays: `14 March, 2026` is one candidate.

The model reads each candidate with its whitespace collapsed to single spaces. The returned
`start` and `end` always point into the original document (zero-based, end-exclusive), and
`text` is exactly `document[start:end]`, so `Northwind  Paper   Supply` comes back with its
double spaces even though the model saw `Northwind Paper Supply`.

### Known limits

- A value must sit inside one line. Values that wrap across lines are never offered.
- A line of up to 22 words gets every run of words as a candidate. Past that, the longest runs
  are the ones left out, so a long value on a long line may not be offered.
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

The second asks which line, with each line keyed by its line number in the file (the first four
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

The third asks which substring of the chosen line:

```json
"invoice_number:span": {
  "type": "choice",
  "instructions": "Which option is exactly the invoice number, with nothing before or after it? It appears in this line: Invoice number: INV-2026-0042",
  "criteria": {
    "option 1": "Invoice number: INV-2026-0042",
    "option 2": "Invoice",
    "option 3": "number",
    "option 4": "INV-2026-0042",
    "option 5": "Invoice number",
    "option 6": "number: INV-2026-0042"
  }
}
```

The server answers each question under the same key, in the shape of the
[public schema](../../src/strands_decider/schema.py). The numbers below only show the shape;
they were not recorded from a model:

```json
{
  "answers": {
    "invoice_number:span": {
      "type": "choice",
      "choice": "option 4",
      "probabilities": {"option 1": 0.07, "option 2": 0.01, "option 3": 0.01, "option 4": 0.88, "option 5": 0.01, "option 6": 0.02},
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
