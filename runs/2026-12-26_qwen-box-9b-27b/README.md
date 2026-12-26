# Box on Qwen3.5-9B and Qwen3.8-27B, against Qwen3.5-4B (2026-12-26)

Box questions on the dense Qwen bases with `--images on`, decisio 0.69.0 from PyPI, vLLM 0.31.0, one RTX PRO 6000 Blackwell (96 GB, 600 W).
The tables and the method are in `EVAL_CARD.md` section 10.15; the docs are `docs/box.md` and `docs/api.md` ("Box questions").

- `results.json`: per base, the wire checks, the corner check, the Box figures per part (S, R) and for the items with a picture over 1,146,880 pixels and the others, the paired intervals against Qwen3.5-4B, the confidence ECE over all 358 reporting items raw and through the isotonic map fitted on the calibration half (`decisio.readout.box.fit_confidence_map`), the mean IoU against one fixed box, timing and tokens.
- `wire_<base>.json`: the eight wire checks (status, error type and message, `x-decisio-box`, answer keys).
- `corner_<base>.json`: a black 120-pixel square in each corner of a white 480-pixel picture, "the black square".
- `grid_<base>.json` (9B and 27B; run after the bars were set, as a diagnosis): a black square in the lower right quarter of plain white pictures of side 320 to 1,280 pixels, IoU against the truth and against the square's pixel coordinates read as the 0-1000 grid.
- `versions.txt`, `gpu.txt`, `argv_qwen35_4b` (the other bases' commands differ only in `--base`).

The items are the Box items of section 10.1 (generated scenes S and Open Images photographs R), reporting half 358, calibration half 342; the request bodies are the ones behind 10.3 and 10.12, sent byte for byte.
