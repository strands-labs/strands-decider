# OCR page field boxes evaluation

The measurements behind
[examples/ocr_page_field_boxes](../../examples/ocr_page_field_boxes/README.md#which-model): how
often the example boxes a field's value, and how often it leaves a blank field empty, on PDF
pages from [ExtractBench](https://huggingface.co/datasets/llamaindex/ExtractBench) and scanned
forms from [FUNSD](https://guillaumejaume.github.io/FUNSD/).

| File | What it does |
| --- | --- |
| [`rows.json`](rows.json) | Names every field of the evaluation by its public identifier |
| [`data.py`](data.py) | Rebuilds the rows from the two datasets, renders the PDF pages and runs the OCR |
| [`run.py`](run.py) | Asks a running server about each field through the example's `find_fields`, and writes one record per field |
| [`metrics.py`](metrics.py) | Scores the records |

## Run it

Run every command from the repository root. The data step needs no GPU:

```bash
pip install strands-decider==0.4.0 pypdfium2==5.15.2 rapidocr-onnxruntime==1.4.4 onnxruntime==1.32.0
python -m evaluation.ocr_page_field_boxes.data --out data
```

It downloads the two datasets, renders the PDF pages and runs the OCR on 270 pages, which took
9 minutes on 48 CPU cores. If `import cv2` fails on a machine without display libraries,
replace `opencv-python` with `opencv-python-headless`.

Then start a server and run the evaluation against it:

```bash
strands-decider serve StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611 \
  --revision 099eb33e6c4ac0dafc967f73c0042a0cf3e78758 --port 8099

python -m evaluation.ocr_page_field_boxes.run --data data --out results/26B-A4B \
  --revision 099eb33e6c4ac0dafc967f73c0042a0cf3e78758 --hardware "A100 80 GB"
```

`--revision` and `--hardware` are only written into the summary. `--url` takes the server's
address, or several servers of the same model separated by commas, and the fields are shared
among them. `--limit 20` asks 20 fields, to try the setup first. `--no-image --parts test` is
the run without the page image. A run that stops can be started again with the same command.

## What is fixed

| What | How |
| --- | --- |
| Models and package | The five v2 sizes at the Hub revisions in [the results](#results), served by `strands-decider serve` from `strands-decider` 0.4.0, with PyTorch 2.15.0 and Transformers 5.24.1 in the recorded run |
| Rows | `rows.json` lists every field by a public identifier: an ExtractBench case and schema key, or a FUNSD form and entity. `data.py` reads the rest from ExtractBench at revision `cf8568882e56774bc550a58e054d88620176eb27` and from the FUNSD archive with SHA-256 `c31735649e4f441bcbb4fd0f379574f7520b42286e80b01d80b445649d54761f` |
| Pages and OCR | `pypdfium2` 5.15.2 renders a PDF page at 150 DPI, a FUNSD page is the dataset's scan, and `rapidocr-onnxruntime` 1.4.4 reads both. `data/summary.json` keeps every version |
| Prompt | A field is described as `the value filled in for "<label>"`, with the label written as a JSON string. The questions are the example's |
| Candidates | The example's rules. `run.py` imports `find_fields` from the example and calls it once per field |
| Cutoff | The example's `PRESENT` (0.5). A second cutoff is chosen for each model on each dataset's `dev` fields only, as the one with the highest score, and then applied to `test` |
| Scorer | `metrics.py`, version 1. Each `summary.json` keeps the version |
| Per-row outputs | `records.jsonl`, one record per field: the `noul` score, the returned box, its IoU with the accepted boxes, the scores of the two choices, and the tokens and time of each request. A record holds no text of the page |
| Latency | One GPU per server, bfloat16, and one request in flight per server. `latency_ms` is the server's own time for a request |

## The rows

A row is one field of one page. A field is filled when the page shows a value for it, and blank
when it does not.

- In ExtractBench (the short split) a field is a top-level text or number property of the
  document's schema, named by the schema's title for it. It is filled when the expected value
  is not null, and its accepted boxes are the evidence boxes a person verified, on the page of
  the first one. It is blank when the expected value is null, on one-page documents only,
  because a missing value has no page.
- In FUNSD a field is an entity labelled "question", named by its text. It is filled when it
  links to exactly one "answer" entity, whose box is the accepted box, and blank when it links
  to nothing.

A field was left out when its name is repeated on the form or in the schema, or is shorter
than 2 characters or longer than 80. The rows were then drawn once at random and are fixed in
`rows.json`, except FUNSD's `test` part, which is every other such field of FUNSD's test split.

| Part | ExtractBench | FUNSD | Use |
| --- | --- | --- | --- |
| `dev` | 195 filled, 65 blank | 195 filled, 65 blank | The example's wording, candidate rules and `PRESENT` were picked on these fields |
| `test` | 300 filled, 100 blank | 270 filled, 332 blank | Nothing was picked on these fields. They are the ones reported |

The two parts share no field, but they share documents. Every ExtractBench `test` field and
575 of the 602 FUNSD ones are on a document that also has `dev` fields.

## Scores

| Score | What it is |
| --- | --- |
| Value boxed | The share of filled fields whose returned box has an IoU of 0.5 or more with an accepted box |
| Blank left empty | The share of blank fields that get no box |
| Score | 0.75 x value boxed + 0.25 x blank left empty. The cutoff from `dev` is the one that makes it highest |

`run.py` calls `find_fields` with `present=0`, so every field comes back with a box and its
`noul` score, and `metrics.py` applies the cutoff: a field under it counts as returned empty.
`summary.json` also has the value boxed at an IoU of 0.75. A field whose request failed counts
as wrong.

## Results

The five v2 sizes, each server on one NVIDIA A100 80 GB:

| Model | Hub revision |
| --- | --- |
| E2B | `eca68159a790d1e7ff93559d166dc3fbe24d5975` |
| E4B | `1717bca732ba4ef8c8c531fbc9875fafaf858811` |
| 12B | `41d5dc0d20a4deb2835690eb7529ee92463f6c9f` |
| 26B-A4B | `099eb33e6c4ac0dafc967f73c0042a0cf3e78758` |
| 31B | `ddaf9e068f5277e17a3e1d7ae7ffdecbd67fbebb` |

Every table below is the `test` part: 300 filled and 100 blank fields on ExtractBench, 270
filled and 332 blank on FUNSD. No request failed.

With the page image, at the example's `PRESENT` (0.5):

| Model | ExtractBench: value boxed | Blank left empty | FUNSD: value boxed | Blank left empty |
| --- | --- | --- | --- | --- |
| E2B | 27.3 | 94.0 | 41.9 | 75.9 |
| E4B | 54.0 | 71.0 | 61.5 | 73.2 |
| 12B | 48.3 | 53.0 | 60.4 | 68.1 |
| 26B-A4B | 67.3 | 84.0 | 65.2 | 82.2 |
| 31B | 73.0 | 94.0 | 64.4 | 85.2 |

A cell over 270 to 332 fields has a 95% interval of at most 6 points either way, and the
blank ExtractBench cells, over 100 fields, of at most 10.

The same requests at the cutoff each model got from its `dev` fields:

| Model | ExtractBench: cutoff | Value boxed | Blank left empty | FUNSD: cutoff | Value boxed | Blank left empty |
| --- | --- | --- | --- | --- | --- | --- |
| E2B | 0.48 | 28.7 | 92.0 | 0.52 | 40.7 | 79.2 |
| E4B | 0.54 | 51.0 | 80.0 | 0.49 | 61.5 | 72.6 |
| 12B | 0.60 | 47.7 | 68.0 | 0.75 | 55.2 | 92.5 |
| 26B-A4B | 0.33 | 70.0 | 78.0 | 0.55 | 64.1 | 84.3 |
| 31B | 0.76 | 69.3 | 99.0 | 0.46 | 64.4 | 84.6 |

Without the page image (`--no-image`), at `PRESENT`:

| Model | ExtractBench: value boxed | Blank left empty | FUNSD: value boxed | Blank left empty |
| --- | --- | --- | --- | --- |
| E2B | 19.0 | 92.0 | 24.4 | 75.9 |
| E4B | 41.7 | 80.0 | 52.2 | 64.8 |
| 12B | 49.0 | 40.0 | 57.0 | 68.7 |
| 26B-A4B | 62.0 | 81.0 | 60.4 | 78.3 |
| 31B | 70.3 | 93.0 | 61.1 | 87.0 |

What a field costs with the page image, at `PRESENT`: the requests sent for it, and the
median of its input tokens and of the server's seconds. The median field is on a page of
132.5 OCR lines in ExtractBench and 49 in FUNSD.

| Model | ExtractBench: requests | Input tokens | Seconds | FUNSD: requests | Input tokens | Seconds |
| --- | --- | --- | --- | --- | --- | --- |
| E2B | 1.33 | 10,513 | 1.14 | 1.36 | 5,177 | 0.39 |
| E4B | 1.47 | 11,101 | 1.74 | 1.44 | 5,179 | 0.64 |
| 12B | 1.61 | 12,400 | 3.92 | 1.47 | 5,180 | 1.33 |
| 26B-A4B | 1.49 | 11,140 | 2.49 | 1.41 | 5,177 | 1.07 |
| 31B | 1.48 | 11,140 | 9.25 | 1.40 | 5,177 | 3.04 |

**Recorded results:** [ocr-page-field-boxes-eval-2026-12-18](https://github.com/sangminwoo/strands-decider/releases/tag/ocr-page-field-boxes-eval-2026-12-18),
made with this harness at commit `6879c28` on one NVIDIA A100 80 GB per server, with the commands
above. It holds each model's `summary.json` and `records.jsonl`, with and without the page
image, and the data step's `summary.json`. Each summary also has the `dev` scores, the value
boxed at an IoU of 0.75 and the share the first request boxes alone.

To score a `records.jsonl` again:

```python
from pathlib import Path
from evaluation.ocr_page_field_boxes import run

print(run.score(list(run.load(Path("results/26B-A4B/records.jsonl")).values())))
```

## Limits

- Only the five sizes of one model family have run through this harness, so the numbers are
  directional. They compare those sizes with each other and say nothing about other tools.
- The OCR is part of what is measured. No OCR line and no part of one reaches an IoU of 0.5 for
  22% of the filled ExtractBench `test` fields and 24% of the FUNSD ones, and those fields
  cannot be boxed whatever the model picks.
- Nearly all `test` fields are on documents that also have `dev` fields, so they are new
  fields but not new layouts.
- The recorded data step ran on x86-64 Linux. On another platform the OCR can read some lines
  differently, and the scores move with them.
- A FUNSD field counts as blank when its "question" entity links to no answer. Some of those
  are headings or checkbox captions, not fields a person left blank.
