<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright contributors to the decisio project -->

# Box questions: where is it in the picture

A Box question finds where something is in an image and answers with one box.
Use it to crop the part of a photo that matters, to point a person at it, or to check that a thing sits where the state says it does.
It runs on a Gemma server, a Qwen3.5-4B server (`tachara-ai/Decisio-mini-4b-v1` included) or a Qwen3.8-27B server started with `--images on`; the wire is in [api.md](api.md#box-questions), and what is different on the Qwen bases is [below](#box-on-qwen35-4b).
Qwen3.5-9B does not answer Box questions: a request with one is refused with 422 ([why](#not-on-qwen35-9b)).

## Asking

```json
{"state": "The listing photo: PHOTO",
 "questions": {"mug": {"type": "box", "instructions": "the blue mug"}},
 "assets": {"PHOTO": {"type": "image", "format": "png", "data_base64": "..."}}}
```

- Say what to find in `instructions`: a short noun phrase ("the red car on the left", "the price tag").
  Without instructions the question finds the main subject.
- Say which image when there are several, by the name the state gives it: "the red star in scene_b.png".
  Put a label before each image in the state so the names are in the text the model reads.
- Give the target as a picture by putting the image in the question: `"the shape in SCENE that matches the shape in REFERENCE"`, with both as assets.
  An image in a question's instructions belongs to that question and is not seen by the others.
- Ask one thing per question.
  A Box answer is one box; to find three mugs, ask for "the left mug", "the middle mug" and "the right mug", in one request.

## Reading the answer

```json
{"mug": {"type": "box", "box": {"top": 0.12, "bottom": 0.58, "left": 0.31, "right": 0.66}, "confidence": 0.93}}
```

The edges are fractions of the image you sent: multiply `left` and `right` by its width and `top` and `bottom` by its height to crop.

```python
x0, x1 = round(b["left"] * width), round(b["right"] * width)
y0, y1 = round(b["top"] * height), round(b["bottom"] * height)
crop = image.crop((x0, y0, x1, y1))
```

The edges are an expected value over the digits the model considered, not only its first guess, so a box the model was unsure about sits between its candidates.

## Confidence, and "is it there"

A Box question always answers with a box, as the wire has no "not found" form.
When the model itself writes that the target is absent (`null` where the box would be), decisio answers the whole image (`top` 0, `bottom` 1, `left` 0, `right` 1) at `confidence` 0.0, and the `x-decisio-box` header and the question's `timing.box` entry carry `absent`.
The presence read is still read and is unchanged.
The model does not always say so for an absent target, so pairing with a noul question is still the way to ask "is it there".
When the target may not be in the picture, the answer's `confidence` is the signal: it is the probability that the target is in the picture, from a yes/no read of the same image on the same prefix, times how sure the model is of the box's edges.
Pair the Box with a noul question for a decision your code makes ("is there a mug?") and use the Box only where that answers yes:

```json
{"has_mug": {"type": "noul", "instructions": "Is there a mug in the picture?"},
 "mug": {"type": "box", "instructions": "the mug"}}
```

Until a calibration for the served model is loaded (`--box-confidence FILE`, or `box_confidence.json` in the model's folder), `confidence` is that product and not a measured rate: use it to rank and to compare, not as a probability of a correct box.

## Large images

An image is read at a fixed number of pieces (`--image-budget`), so a large image gives each object fewer.
A small object in a large image is found better when you crop the image to the region first and ask again in the crop; the fractions then refer to the crop.
A higher `--image-budget` (560 on a Gemma base, 1120 on Qwen3.5-4B) spends more tokens per image and helps in the same way.

## Limits

- One box per question, never none: a target the model calls absent is answered by the whole image at confidence 0.
- Not served with two orders, abstention, a task, or a request that asks for `"layout": "header"`; the server needs `--images on` on a Gemma base on vLLM, on Qwen3.5-4B on vLLM or on a Mac, or on Qwen3.8-27B on vLLM (not `--image-model`, not the MLX backend with a Gemma base, and not Qwen3.5-9B).
- A Box question is always read under the plain layout, whatever the server's default, so a request without `"layout"` is answered on a Gemma base too.
- A request that mixes a Box with other questions on a server whose layout is the header one reads the state twice: once for the other questions under the header layout, and once for the Box questions and their presence reads under the plain layout.
  The `x-decisio-prompt` header reports the layout of the other questions, and `timing.box.layout` says `plain`.
- A Box question writes up to 32 tokens, so it costs more than a noul or choice question; several Box questions of one request run as one batch on the cached prefix of the state.
- How accurate the boxes are, how well the confidence tracks them and what a Box costs in time are measured in `EVAL_CARD.md` section 10 (10.3 and 10.7; Qwen3.5-4B's is 10.12, Qwen3.8-27B's and Qwen3.5-9B's 10.15); the confidence is uncalibrated until a calibration is loaded, as above.

## Box on Qwen3.5-4B

Qwen3.5-4B and the models tuned from it (`tachara-ai/Decisio-mini-4b-v1`) answer Box questions on vLLM and on a Mac, with the same wire, headers, confidence and refusals as on the Gemma bases.
What differs:

- **The model's own words.** It is asked in Qwen's grounding format, `{"bbox_2d": [x_min, y_min, x_max, y_max], "label": ...}` in a json fence, x first, on a 0-1000 grid (Gemma's is y first); the server writes the fence, the list and the key and the model writes the four numbers, one greedy generation of at most 32 tokens.
  The numbers are fractions of the picture you sent: the processor's resize, to sides that are multiples of 32 pixels, stretches the picture and the grid with it, so a box in the model's grid is the same box in yours, whatever the size; a picture you padded is the picture it reads.
- **The picture comes first.** The Box turn puts the state's pictures at the start of the turn and the state's text after them (each picture named "[image N]" there), with no system turn: this model finds an object about 0.28 mean IoU better so than with the state's words before the picture, which is how a request with a label such as `photo: PHOTO` would otherwise read.
  The presence read beside it is the decision route's own prompt.
- **No "absent" reply.** The model never writes `null` for a box, because its reply starts inside the list the server wrote; an absent target gets a box and a low `confidence` (the presence read), never the whole image at 0.0.
  Pair a Box with a noul question for "is it there"; the Box's own `confidence` separates present from absent targets with an AUROC of 0.83 on the generated scenes (Gemma 4 12B: 0.97).
- **Accuracy: clearly below Gemma 4 12B on generated scenes, close on photographs.** Decisio-mini-4b-v1 at `--image-budget` 1120, vLLM: on generated scenes, mean IoU 0.63 and 67% of boxes at IoU 0.5 or more (Gemma 4 12B at 560: 0.93 and 99%); on real photographs, 0.79 and 87% (12B: 0.83 and 87%).
  Decide by the picture: a photograph of an everyday object is found about as well as by the 12B, a small shape among distractors or on a form is found much less well.
  The base model, Qwen3.5-4B, reads the same (0.62 and 64% on scenes, 0.80 and 87% on photographs at 560), so the tuning did not move it.
  The numbers, the other budgets, the confidence's calibration and the comparison are in `EVAL_CARD.md` section 10.12.
- **Time.** A Box question on the 4B took 0.43 s on a card (budget 560) and 6.9 s on a Mac, one per request.
- **Large pictures.** `--image-budget` is the most tokens a picture may take (1120 unless set), so a small object in a large picture is read at what the budget allows: 1120 reads about twice the detail of 280 per side.

## Box on Qwen3.8-27B

Qwen3.8-27B (`--base qwen3.8-27b`, FP8, vLLM only) answers Box questions as Qwen3.5-4B does above: the same dialect, the pictures first, no "absent" reply, the same wire, headers, confidence and refusals.
It finds things better:

- **Accuracy: near Gemma 4 12B on generated scenes, a little above the 4B on photographs.** At its default budget, vLLM: on generated scenes, mean IoU 0.91 and 99% of boxes at IoU 0.5 or more (Qwen3.5-4B: 0.66 and 70%; Gemma 4 12B at 560: 0.93 and 99%); on real photographs, 0.82 and 89% (4B: 0.81 and 87%).
  A small shape among distractors, which the 4B often misses, the 27B finds about as well as the 12B.
- **"Is it there".** Its `confidence` separates present from absent targets with an AUROC of 0.93 on the generated scenes (4B: 0.80); a noul question beside the Box is still the way to decide.
- **Time.** A Box question took 1.3 s at the median on one card, one per request (4B: 0.44 s).
- **Large pictures.** Its default budget is 16,384 tokens, so a large picture is read at its own size where the 4B scales it down; the 27B's lead over the 4B is the same on pictures over 1.1 megapixels and on the others.

The numbers and the method are in `EVAL_CARD.md` section 10.15.

## Not on Qwen3.5-9B

A server on `--base qwen3.5-9b` refuses a request with a Box question with 422 (`api_usage_error`, naming the bases that answer one), on vLLM and on a Mac, and `/health` reports `images.box` false.
A request without a Box question is answered as before, images included.
The reason is measured: on plain pictures this model writes the box in the picture's pixels instead of on the 0-1000 grid the server reads (a square at the lower right of an 800-pixel picture came back at about 0.5 to 0.7 instead of 0.62 to 0.88), and the reply looks the same either way, so a box could be wrong with no error.
On the photographs and scenes of the measured set it read like the 4B, which is why a plain-picture check is part of the measurement (`EVAL_CARD.md` section 10.15).
For Box, serve Qwen3.8-27B or Qwen3.5-4B.
