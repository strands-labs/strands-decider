# Object boxes in an image with `choice` and `noul`

Find the box of the object a phrase describes in an image, such as "the red mug" or "the man on
the left", using only the existing question types. Each phrase gets four `choice` questions, one
for each side of the box, and one `noul` that says whether the image shows the object at all. The
box is read from the probabilities of the answers, and every phrase about one image goes in the
same request.

This is zero-shot visual grounding, not object detection. Each phrase gets one box, and the
example does not list every object of a class the way a detector does. The v2 models were trained
on text only, and an image reaches them through the base model's own image input, so the boxes
come from the released weights as they are.

**Pinned to:** `strands-decider` 0.4.0 and
[`StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611`](https://huggingface.co/StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611)
at revision `099eb33e6c4ac0dafc967f73c0042a0cf3e78758`.

![The sample drawing with the boxes the pinned model returned](sample_desk_boxes.png)

## Run it

Offline, against a deterministic stub (no model, no network):

```bash
pip install -e ".[dev]"
pytest -q tests/test_example_image_object_boxes.py
```

Live, against a local server. The 26B-A4B needs one GPU with 80 GB of memory:

```bash
pip install strands-decider==0.4.0
strands-decider serve StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611 \
  --revision 099eb33e6c4ac0dafc967f73c0042a0cf3e78758 --port 8099

python examples/image_object_boxes/find_boxes.py --show-requests
```

With no arguments it reads [`sample_desk.png`](sample_desk.png), a synthetic drawing of a desk,
and asks for four phrases. One of them, "the laptop", names something the drawing does not show.
The drawing was made for this example: [`make_sample.py`](make_sample.py) draws it from flat
shapes with Pillow. It holds no photo and no third-party asset, and it is under this repository's
license, Apache-2.0. Pass your own image and phrases:

```bash
python examples/image_object_boxes/find_boxes.py photo.jpg \
  --phrases '{"dog": "the dog on the left", "ball": "the red ball"}' --pick --draw boxes.png
```

`--pick` adds the second request described below, and `--draw` saves the image with its boxes
drawn on it. `STRANDS_DECIDER_URL` overrides the endpoint (default `http://127.0.0.1:8099`). The
example needs Pillow, which `strands-decider` already installs, and the standard library.

## How it works

The example sends one request per image, whatever the number of phrases. This page calls that
request the look. `--pick` adds a second request, the pick.

1. The example turns the image upright by its EXIF orientation. An image the server would only
   enlarge goes out as it is, as a PNG. A larger one is reduced first and goes out as a JPEG, at
   a size the server keeps as it is: at most 280 soft tokens of 48 x 48 pixels (960 x 624 for
   the sample). A large photo therefore stays a small upload, and the server does not resize it
   a second time.
2. Four `choice` questions per phrase ask where each side is: ymin, xmin, ymax and xmax. The
   options of each are the 51 positions 0, 20, ... 1000, in thousandths of the image's height
   (ymin, ymax) or width (xmin, xmax).
3. One `noul` per phrase, in the same request, asks whether the image shows the object. A score
   below `PRESENT` (0.3) ends that phrase with `"box": null`.
4. The example reads the box from the four answers. On each axis it takes the pair of positions,
   low side and high side, with the largest product of probabilities among the pairs where low is
   under high, so a box always has a size. A phrase whose sides leave no such pair with a product
   above 0 gets `"box": null`.
5. With `--pick`, a second request checks the box. The four sides are answered independently, so
   one of them can land on a neighboring object. The pick is one more `choice` per phrase whose
   options are whole boxes, written as numbers. The look's own box comes first, then every other
   box that can be made of each side's two likeliest peaks (local maxima of at least 0.02, two
   or more positions apart), most likely first, 17 at most. The option with the highest score is
   the answer, and ties go to the earliest. A phrase whose look leaves a single box is not asked.

`box` is `[left, top, right, bottom]` in pixels of the upright image at its original size.
`positions` is the same box as the model chose it, `[ymin, xmin, ymax, xmax]` in thousandths.

Every question quotes the phrase as a JSON string, so a quote or a backslash inside it is escaped.

The questions about one phrase cannot see the questions about another. The server answers the
questions of a request in one batch, though, so a phrase's scores can differ slightly from the
ones it gets alone, and a box that was nearly tied with another can change. Each phrase adds
about 1,930 input tokens to the first request.

### Which model

Use the 26B-A4B, which the example is pinned to, or the 31B. The numbers below are directional.
They come from [evaluation/image_object_boxes](../../evaluation/image_object_boxes/README.md),
on phrases that were not used to design the example. The first two columns are the share of 400
phrases from the RefCOCO validation split whose box has an IoU of at least 0.5 with the
annotated box, with a box returned for every phrase (`present=0`). The last two columns use the
`noul` score at the default `PRESENT`. They show how many of those 400 phrases keep their box,
and how many of 200 gRefCOCO phrases that describe nothing in their image get none.

| Model | One request | With the pick | Box kept | No box when absent |
| --- | --- | --- | --- | --- |
| E2B | 20.2 | 14.0 | 89.0 | 79.5 |
| E4B | 44.0 | 49.5 | 90.0 | 84.5 |
| 12B | 69.8 | 76.0 | 93.8 | 79.0 |
| 26B-A4B | 79.8 | 84.0 | 94.8 | 88.0 |
| 31B | 80.2 | 83.0 | 94.5 | 86.5 |

The pick raises every size but the E2B.

### Known limits

- Each phrase gets one box. A phrase that fits two objects gets one of them, and a phrase about
  a group ("the two dogs") still gets a single box.
- Positions are 20 thousandths apart, so a side can be off by 1% of the image even when the model
  picks the nearest position. That is little for a large object and a lot for a small one.
- The server reads an image at 280 soft tokens or fewer, about 0.65 megapixels. It does not see
  finer detail, whatever the size of the photo.
- `PRESENT` trades missed objects for wrong boxes. Raise it to return fewer boxes for things that
  are not there, lower it to drop fewer boxes for things that are.
- The scores are model scores, not calibrated confidence. `look_score` is the product of four
  shares, so it is small even for a good box. `pick_score` is a share among the boxes offered,
  and it can be high when every offered box is wrong.
- The wording of the questions, `STEP`, `PRESENT` and the pick's constants were checked only on
  RefCOCO and gRefCOCO photos. Check them on your own images before relying on them.

## The exact requests

`find_boxes.py --show-requests` prints every request and raw response, with the image shortened
to its length. For the sample, the first request carries five questions for each of the four
phrases. Two of the five about the mug (47 of the 51 positions left out):

```json
{
  "state": "",
  "images": ["<base64 JPEG, 69,708 characters>"],
  "questions": {
    "mug:xmin": {
      "type": "choice",
      "instructions": "The bounding box of the object this phrase describes: \"the red mug\" is [ymin, xmin, ymax, xmax], with coordinates normalized to 0-1000: 0 is the top or left border of the image and 1000 the bottom or right border. Which value is closest to xmin?",
      "criteria": {"0": null, "20": null, "40": null, "1000": null}
    },
    "mug:present": {
      "type": "noul",
      "instructions": "The image shows the object this phrase describes: \"the red mug\"."
    }
  }
}
```

The server answers each question under the same key, in the shape of the
[public schema](../../src/strands_decider/schema.py). This response was recorded from the pinned
model on one A100 (80 GB). It shows three of the 20 answers and the four likeliest of the 51
positions:

```json
{
  "model": "strands-decider-26B-A4B-gemma4-v2-2611",
  "answers": {
    "mug:xmin": {
      "type": "choice",
      "choice": "420",
      "probabilities": {"400": 0.1011, "420": 0.7061, "440": 0.0309, "480": 0.0134},
      "confidence": 0.7003
    },
    "mug:present": {"type": "noul", "noul": 0.9764},
    "laptop:present": {"type": "noul", "noul": 0.0349}
  },
  "usage": {"input_tokens": 8008, "output_tokens": 20},
  "latency_ms": 1061.99
}
```

With `--pick`, the second request asks one `choice` per phrase that is present. The look left six
boxes for the mug:

```json
"mug:pick": {
  "type": "choice",
  "instructions": "The bounding box of the object this phrase describes: \"the red mug\" is [ymin, xmin, ymax, xmax], with coordinates normalized to 0-1000: 0 is the top or left border of the image and 1000 the bottom or right border. Which box is it?",
  "criteria": {
    "[720, 420, 900, 560]": null,
    "[720, 420, 900, 500]": null,
    "[720, 420, 800, 560]": null,
    "[840, 420, 900, 560]": null,
    "[720, 420, 800, 500]": null,
    "[840, 420, 900, 500]": null
  }
}
```

The example turns the answers into one result per phrase. The mug is drawn at
`[410, 472, 536, 580]`, and a phrase under `PRESENT` has `"box": null`:

```json
{
  "mug": {
    "phrase": "the red mug",
    "present": 0.9764,
    "box": [403.2, 460.8, 537.6, 576.0],
    "positions": [720, 420, 900, 560],
    "look_score": 0.1561,
    "pick_score": 0.973
  },
  "laptop": {
    "phrase": "the laptop",
    "present": 0.0349,
    "box": null,
    "positions": null,
    "look_score": null,
    "pick_score": null
  }
}
```

`pick_score` is `null` without `--pick`. It is also `null` when the look left a single box,
because the pick is not asked then.
