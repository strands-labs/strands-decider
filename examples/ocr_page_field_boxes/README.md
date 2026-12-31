# Field boxes on an OCR page with `noul` and `choice`

Find where a field's value is on a page, such as "the invoice date" or "the total amount due",
from the page's OCR lines, using only the existing question types. For each field, a `noul` says
whether the page shows the value at all and a `choice` picks the OCR line that holds it. A second
`choice` then picks the part of that line that is exactly the value, so "Invoice date: March 4,
2027" loses its printed label. Every field of a page goes in the same two requests.

This is OCR candidate selection, not general object detection. The model picks among the pieces
of text an OCR engine already found, so a returned box is always the box of an OCR line, or the
union of the boxes of neighboring words of one line. The example runs no OCR itself. The page
file carries the text and its boxes.

**Pinned to:** `strands-decider` 0.4.0 and
[`StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611`](https://huggingface.co/StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611)
at revision `099eb33e6c4ac0dafc967f73c0042a0cf3e78758`.

![The sample page with the boxes the pinned model returned](sample_page_boxes.png)

## Run it

Offline, against a deterministic stub (no model, no network, no OCR engine):

```bash
pip install -e ".[dev]"
pytest -q tests/test_example_ocr_page_field_boxes.py
```

Live, against a local server. The 26B-A4B needs one GPU with 80 GB of memory:

```bash
pip install strands-decider==0.4.0
strands-decider serve StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611 \
  --revision 099eb33e6c4ac0dafc967f73c0042a0cf3e78758 --port 8099

python examples/ocr_page_field_boxes/find_fields.py --show-requests
```

With no arguments it reads [`sample_page.json`](sample_page.json), the OCR lines of a synthetic
invoice, sends [`sample_page.png`](sample_page.png) with them, and asks for five fields. One of
them, the purchase order number, is printed on the invoice with nothing filled in. Pass your own
page and fields:

```bash
python examples/ocr_page_field_boxes/find_fields.py page.json --image page.png \
  --fields '{"total": "the total amount due", "date": "the invoice date"}' --draw boxes.png
```

`--image` is optional. `--draw` needs it, and saves the page with the returned boxes drawn on
it. `STRANDS_DECIDER_URL` overrides the endpoint (default `http://127.0.0.1:8099`). The example
uses the standard library, and Pillow (which `strands-decider` already installs) for `--draw`.

## The page file

A page is a JSON file of OCR lines, each with its box and, if the OCR engine gives them, its
words:

```json
{
  "width": 850,
  "height": 1100,
  "lines": [
    {
      "text": "Total due",
      "box": [0.6588, 0.6082, 0.7624, 0.6218],
      "words": [
        {"text": "Total", "box": [0.6588, 0.6082, 0.7153, 0.6218]},
        {"text": "due", "box": [0.72, 0.6082, 0.7624, 0.6218]}
      ]
    }
  ]
}
```

A box is `[left, top, right, bottom]` in fractions of the page width and height, with
`0 <= left < right <= 1` and `0 <= top < bottom <= 1`. An OCR engine can return a box that
reaches a little past the page edge, and `read_page` cuts a box that is at most `OVERSHOOT`
(0.02) outside back to the page. It raises a `ValueError` that names the line or the word of any
other box, such as one in pixels. `words` is optional, and a line without it is never narrowed.
The words of a line must be in its text, in reading order.
`read_page` raises a `ValueError` for a word that is not, so a page the example cannot use fails
before any request goes out. `width` and `height` are the size of the page image in pixels, for
turning a box back into pixels. The example does not read them.

The sample page is synthetic. [`make_sample.py`](make_sample.py) drew it and wrote the box of
every line and word from the font's metrics, so no OCR engine ran and the text has no reading
errors. Run it to make the two files again.

## How it works

The example sends two requests per page, whatever the number of fields. Both have the same
`state`, which lists the page's OCR lines in reading order with their boxes in thousandths of the
page:

```text
Text on the page in reading order, each piece with its box [left, top, right, bottom] on a 0-1000 page scale:
[1] "Cascade Supply Co." at [82, 63, 398, 87]
[2] "INVOICE" at [753, 61, 908, 83]
[3] "480 Alder Avenue" at [82, 99, 249, 111]
```

The text of a line is written as a JSON string, so a quote or a backslash inside it is escaped.

1. The first request asks two questions per field. A `noul` asks whether the page shows the
   field, and a score below `PRESENT` (0.5) ends that field with an empty result. A `choice` asks
   which OCR line is the field's value. Each option is a line as the state lists it, with its
   box, so two lines with the same text are different options.
2. The page image, when you give one, goes with every request that picks a line: the first
   request, and each round after it on a page of more than 255 lines.
3. The second request asks one `choice` for each field that is present: which part of its line is
   exactly the value. The whole line is the first option, so a line that is all value stays
   whole. The other options are runs of neighboring words of the line.
4. The result for a field is the chosen text and its box, which is the line's box or the union of
   the chosen words' boxes. An absent field has `"text": null` and `"box": null`.

The questions about one field cannot see the questions about another, so the fields of a page
can share the two requests. The server reads the state once per request, and each field adds
about 38 input tokens per OCR line to the first request, because its `choice` lists the lines
again as options. For the sample page of 41 lines and five fields, the first request is 9,603
input tokens and the second is 1,980.

### Candidate rules

The candidates are deterministic, and they stay within the 255 options one `choice` accepts.

- The example offers the lines in reading order: row by row from the top of the page, and left
  to right inside a row. A line is on a row when its vertical center is inside the row's first
  line, or that line's center is inside it, so a label stays before the value beside it when
  one of the two has taller glyphs. It ranks a page of more than 255 lines in rounds. Each round
  is one more request, and picks a winner from groups of at most 255 lines, until one line is
  left.
- The parts of a line are the whole line, then every run of neighboring words that has a letter
  or a digit, shortest first and left to right, until 255 are offered. On a line of more than 22
  words the longest runs are the ones left out.
- The option with the highest probability wins, and ties go to the earliest option.

### Which model

Use the 26B-A4B, which the example is pinned to, or the 31B. The numbers below are directional.
They come from [evaluation/ocr_page_field_boxes](../../evaluation/ocr_page_field_boxes/README.md),
on fields that were not used to design the example: PDF pages from
[ExtractBench](https://huggingface.co/datasets/llamaindex/ExtractBench) (300 filled fields and
100 blank ones) and scanned forms from [FUNSD](https://guillaumejaume.github.io/FUNSD/) (270
and 332), with OCR lines from RapidOCR. A filled field counts when the returned box has an IoU
of at least 0.5 with the annotated box of its value, and a blank field counts when its result
is empty. Every request carried the page image, and `PRESENT` was the default.

| Model | ExtractBench: value boxed | Blank left empty | FUNSD: value boxed | Blank left empty |
| --- | --- | --- | --- | --- |
| E2B | 27.3 | 94.0 | 41.9 | 75.9 |
| E4B | 54.0 | 71.0 | 61.5 | 73.2 |
| 12B | 48.3 | 53.0 | 60.4 | 68.1 |
| 26B-A4B | 67.3 | 84.0 | 65.2 | 82.2 |
| 31B | 73.0 | 94.0 | 64.4 | 85.2 |

The page image is optional. Send it when you have it: without it the 26B-A4B boxes 62.0 of the
ExtractBench values and 60.4 of the FUNSD ones, and the 31B boxes 70.3 and 61.1.

### Known limits

- The model can only pick what the OCR found. A value the OCR missed or misread cannot come back
  right, and a value that runs over several lines, such as an address, gets one line of it. On
  the pages above, no line and no part of a line reaches an IoU of 0.5 with the annotated box
  for 22% of the filled ExtractBench fields and 24% of the FUNSD ones.
- Each field gets one box. A field the page shows twice gets one of the two.
- `PRESENT` trades missed values for boxes on blank fields. Raise it when blank fields come back
  with a box, and lower it when filled ones come back empty. At 0.5 the 12B leaves only 53% of
  ExtractBench's blank fields empty, and the evaluation lists the cutoff that suited each model
  on its development fields.
- A dense page makes a long request, because every field lists the page's lines again. On the
  ExtractBench pages above, of about 130 lines, a field costs the 26B-A4B a median of 11,140
  input tokens and 2.5 s on one A100 80 GB. If the server runs out of memory, ask for fewer
  fields per request.
- The v2 models were trained on text only, and the page image reaches them through the base
  model's own image input at 280 soft tokens or fewer, about 0.65 megapixels for the whole
  page. The model reads the text from the OCR lines, with or without the image.
- The reading order is a simple rule, and on a page with columns it mixes the columns line by
  line. Each option carries its box, so the model still sees where a line is.
- A line that repeats a word offers the same text twice, and the model cannot tell the two
  apart.
- The scores are model scores, not calibrated confidence. `line_score` and `part_score` are
  shares among the options offered, so they can be high when the right piece was not offered.
- The wording of the questions and `PRESENT` were picked on English PDF pages and scanned forms.
  Check them on your own pages before relying on them.

## The exact requests

`find_fields.py --show-requests` prints every request and raw response, with the image shortened
to its length. For the sample, the first request carries two questions for each of the five
fields. The two about the invoice date, with the state cut short and 37 of the 41 line options
left out:

```json
{
  "state": "Text on the page in reading order, each piece with its box [left, top, right, bottom] on a 0-1000 page scale:\n[1] \"Cascade Supply Co.\" at [82, 63, 398, 87]\n[2] \"INVOICE\" at [753, 61, 908, 83]\n...",
  "images": ["<base64 image, 98,252 characters>"],
  "questions": {
    "invoice_date:present": {
      "type": "noul",
      "instructions": "The page shows the invoice date."
    },
    "invoice_date:line:0": {
      "type": "choice",
      "instructions": "Which piece of text on the page is the invoice date? It is the value written or filled in on the page, never the printed label, question or heading that names the field.",
      "criteria": {
        "5": "\"Invoice no: INV-20417\" at [82, 182, 291, 194]",
        "6": "\"Invoice date: March 4, 2027\" at [588, 182, 851, 196]",
        "7": "\"PO number:\" at [82, 208, 193, 220]",
        "8": "\"Due date: April 3, 2027\" at [588, 207, 802, 224]"
      }
    }
  }
}
```

The server answers each question under the same key, in the shape of the
[public schema](../../src/strands_decider/schema.py). This response was recorded from the pinned
model on one A100 (80 GB). It shows three of the ten answers and four of the 41 lines:

```json
{
  "model": "strands-decider-26B-A4B-gemma4-v2-2611",
  "answers": {
    "invoice_date:present": {"type": "noul", "noul": 0.9949},
    "invoice_date:line:0": {
      "type": "choice",
      "choice": "6",
      "probabilities": {"5": 0.0028, "6": 0.9591, "7": 0.0008, "8": 0.0178},
      "confidence": 0.958
    },
    "purchase_order:present": {"type": "noul", "noul": 0.0072}
  },
  "usage": {"input_tokens": 9603, "output_tokens": 10},
  "latency_ms": 2026.45
}
```

The second request has the same `state` and no image. It asks about three of the five fields,
because the purchase order is absent and the line chosen for the total, "$1,284.50", is one
word. The question about the invoice date offers its line and every shorter run of the line's
five words:

```json
"invoice_date:part": {
  "type": "choice",
  "instructions": "Which part of this line is the invoice date? It is the value written or filled in, never the printed label that names the field. Pick the part that gives exactly the value, no more and no less. The line: \"Invoice date: March 4, 2027\"",
  "criteria": {
    "1": "Invoice date: March 4, 2027",
    "2": "Invoice",
    "3": "date:",
    "4": "March",
    "5": "4,",
    "6": "2027",
    "7": "Invoice date:",
    "8": "date: March",
    "9": "March 4,",
    "10": "4, 2027",
    "11": "Invoice date: March",
    "12": "date: March 4,",
    "13": "March 4, 2027",
    "14": "Invoice date: March 4,",
    "15": "date: March 4, 2027"
  }
}
```

The model gave option 13 a probability of 0.998. The example turns the answers into one result
per field. The box of the invoice date is the union of the fixture's boxes for "March", "4," and
"2027", and the absent field is empty:

```json
{
  "invoice_date": {
    "field": "invoice_date",
    "present": 0.9949,
    "text": "March 4, 2027",
    "box": [0.7165, 0.1827, 0.8506, 0.1964],
    "line_text": "Invoice date: March 4, 2027",
    "line_score": 0.9591,
    "part_score": 0.998
  },
  "purchase_order": {
    "field": "purchase_order",
    "present": 0.0072,
    "text": null,
    "box": null,
    "line_text": null,
    "line_score": null,
    "part_score": null
  }
}
```

`part_score` is `null` when the chosen line has a single part, and `line_score` is `null` on a
page of one line, because those questions are not asked then.
