# Image object boxes evaluation

The measurements behind
[examples/image_object_boxes](../../examples/image_object_boxes/README.md#which-model): how often
the example's box lands on the object a phrase describes, on phrases from
[RefCOCO](https://huggingface.co/datasets/lmms-lab-encoder/RefCOCO), and how often it returns no
box for a phrase that describes nothing in the image, on phrases from
[gRefCOCO](https://huggingface.co/datasets/FudanCVL/gRefCOCO).

| File | What it does |
| --- | --- |
| [`rows.json`](rows.json) | Names every phrase of the evaluation by its public identifier |
| [`data.py`](data.py) | Rebuilds the rows and saves their images from the two datasets |
| [`run.py`](run.py) | Asks a running server about each phrase through the example's `find_boxes`, and writes one record per phrase |
| [`metrics.py`](metrics.py) | Scores the records |

## Run it

Run every command from the repository root. The data step needs no GPU and takes under a minute
once the two files are downloaded (about 210 MB):

```bash
pip install strands-decider==0.4.0 pyarrow==26.0.1
python -m evaluation.image_object_boxes.data --out data
```

Then start a server and run the evaluation against it:

```bash
strands-decider serve StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611 \
  --revision 099eb33e6c4ac0dafc967f73c0042a0cf3e78758 --port 8099

python -m evaluation.image_object_boxes.run --data data --out results/26B-A4B \
  --revision 099eb33e6c4ac0dafc967f73c0042a0cf3e78758 --hardware "A100 80 GB"
```

`--revision` and `--hardware` are only written into the summary. `--url` takes the server's
address, or several servers of the same model separated by commas, and the phrases are shared
among them. `--limit 20` asks 20 phrases, to try the setup first. A run that stops can be
started again with the same command.

## What is fixed

| What | How |
| --- | --- |
| Models and package | The five v2 sizes at the Hub revisions in [the results](#results), served by `strands-decider serve` from `strands-decider` 0.4.0, with PyTorch 2.15.0 and Transformers 5.24.1 in the recorded run |
| Rows | `rows.json` lists every phrase by a public identifier: a RefCOCO `question_id` with the number of the phrase, or a gRefCOCO `sent_id`. `data.py` reads the rest from the first validation shard of `lmms-lab-encoder/RefCOCO` at revision `a5dff0b3194715fda69b2d6a0d2aaafb41eaa407` and from `FudanCVL/gRefCOCO` at revision `81eede59b3ac070049f597d023c0ff08d1fb80e9` |
| Images | The image files as the RefCOCO shard holds them. The example sizes and encodes them itself, with Pillow 13.0.0 in the recorded run |
| Prompt | The phrase, as the dataset gives it. The questions are the example's |
| Candidates | The example's rules. `run.py` imports `find_boxes` from the example and calls it with one phrase at a time |
| Cutoff | The example's `PRESENT` (0.3). A second cutoff is chosen for each model on its `dev` phrases only, as the one with the highest balanced accuracy, and then applied to `test` |
| Scorer | `metrics.py`, version 1. Each `summary.json` keeps the version |
| Per-row outputs | `records.jsonl`, one record per phrase: the `noul` score, the box of the first request and the box the pick chose, each with its score and its IoU with the object's box, and the tokens and time of each request. A record holds no phrase |
| Latency | One GPU per server, bfloat16, and one request in flight per server. `latency_ms` is the server's own time for a request |

## The rows

A row is one phrase about one image.

- A RefCOCO row is one object of a COCO image, with its box and the phrases people wrote for
  it. One of those phrases is asked.
- An absent phrase is a gRefCOCO phrase marked `no_target`: it describes nothing in its image.
  The images are the ones of the same RefCOCO shard.

The rows were drawn once at random and are fixed in `rows.json`:

| Part | RefCOCO phrases | Absent phrases | Use |
| --- | --- | --- | --- |
| `dev` | 600 | 300 | The example's questions, its grid, `PRESENT` and the pick's constants were picked on these phrases |
| `test` | 400 | 200 | Nothing was picked on these phrases. They are the ones reported |

The `test` phrases are on 194 images that no `dev` phrase is about.

## Scores

| Score | What it is |
| --- | --- |
| One request | The share of RefCOCO phrases whose box from the first request has an IoU of 0.5 or more with the object's box |
| With the pick | The same for the box the second request picks (`pick=True`) |
| Box kept | The share of RefCOCO phrases whose `noul` score is at or above the cutoff, so their box is returned |
| No box when absent | The share of absent phrases whose `noul` score is under the cutoff, so they get no box |

`run.py` calls `find_boxes` with `present=0`, so every phrase comes back with a box and its
`noul` score. The first two scores count every phrase, whatever its `noul` score. `summary.json`
also has them with the cutoff applied, where a phrase under it is a miss, and at an IoU of 0.75.
A phrase whose request failed counts as wrong.

## Results

The five v2 sizes, each server on one NVIDIA A100 80 GB:

| Model | Hub revision |
| --- | --- |
| E2B | `eca68159a790d1e7ff93559d166dc3fbe24d5975` |
| E4B | `1717bca732ba4ef8c8c531fbc9875fafaf858811` |
| 12B | `41d5dc0d20a4deb2835690eb7529ee92463f6c9f` |
| 26B-A4B | `099eb33e6c4ac0dafc967f73c0042a0cf3e78758` |
| 31B | `ddaf9e068f5277e17a3e1d7ae7ffdecbd67fbebb` |

Every table below is the `test` part: 400 RefCOCO phrases and 200 absent phrases. No request
failed.

The boxes at an IoU of 0.5, and the `noul` score at the example's `PRESENT` (0.3):

| Model | One request | With the pick | Box kept | No box when absent |
| --- | --- | --- | --- | --- |
| E2B | 20.2 | 14.0 | 89.0 | 79.5 |
| E4B | 44.0 | 49.5 | 90.0 | 84.5 |
| 12B | 69.8 | 76.0 | 93.8 | 79.0 |
| 26B-A4B | 79.8 | 84.0 | 94.8 | 88.0 |
| 31B | 80.2 | 83.0 | 94.5 | 86.5 |

A cell over 400 phrases has a 95% interval of at most 5 points either way, and one over 200
of at most 7.

The boxes at an IoU of 0.75, and the cutoff each model got from its `dev` phrases:

| Model | One request at 0.75 | With the pick at 0.75 | Cutoff | Box kept | No box when absent |
| --- | --- | --- | --- | --- | --- |
| E2B | 1.5 | 0.0 | 0.26 | 91.0 | 77.0 |
| E4B | 13.8 | 16.0 | 0.35 | 87.2 | 87.0 |
| 12B | 45.8 | 51.2 | 0.35 | 90.5 | 84.5 |
| 26B-A4B | 60.8 | 68.5 | 0.30 | 94.8 | 88.0 |
| 31B | 63.0 | 68.8 | 0.47 | 90.0 | 92.0 |

What a phrase costs: the median input tokens and server seconds of the first request, and of
the request the pick adds.

| Model | First request: input tokens | Seconds | Pick: input tokens | Seconds |
| --- | --- | --- | --- | --- |
| E2B | 2,211 | 0.23 | 679 | 0.14 |
| E4B | 2,211 | 0.31 | 748 | 0.16 |
| 12B | 2,211 | 0.49 | 657 | 0.16 |
| 26B-A4B | 2,211 | 0.54 | 716 | 0.29 |
| 31B | 2,211 | 1.10 | 564 | 0.34 |

**Recorded results:** [image-object-boxes-eval-2026-12-18](https://github.com/sangminwoo/strands-decider/releases/tag/image-object-boxes-eval-2026-12-18),
made with this harness at commit `9bfea47` on one NVIDIA A100 80 GB per server, with the commands
above. It holds each model's `summary.json` and `records.jsonl`, and the data step's
`summary.json`. Each summary also has the `dev` scores and the first two columns with the
cutoff applied.

To score a `records.jsonl` again:

```python
from pathlib import Path
from evaluation.image_object_boxes import run

print(run.score(list(run.load(Path("results/26B-A4B/records.jsonl")).values())))
```

## Limits

- Only the five sizes of one model family have run through this harness, so the numbers are
  directional. They compare those sizes with each other and say nothing about other grounding
  models.
- A phrase is asked alone. The server answers the questions of one request in one batch, so a
  phrase asked beside others can get slightly different scores.
- RefCOCO's images are COCO photos. The scores say nothing about screenshots, documents or
  drawings.
