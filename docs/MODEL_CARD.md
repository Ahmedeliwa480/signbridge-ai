# Model card: SignBridge isolated sign classifier v0.1

## What it is

A GRU sequence classifier that reads 8 frames of pose and hand landmarks and returns ranked
Arabic glosses. It is the first working model in the product, not the production model.

## Training data

- KArSL-502, RGB frame mirror `sondosafify/KArSL-502` on Hugging Face.
- Signer 01 only, signs 0001 to 0065 (65 classes), 2,756 clips extracted from one frame shard.
- 8 frames sampled evenly per clip, MediaPipe pose (33 landmarks) plus both hands
  (21 landmarks each), 258 features per frame, normalised by the shoulder midpoint and
  shoulder width so camera distance and signer position do not matter.

## Split

Stratified by sign, held out by recording id: 2,361 clips train, 395 validation.
No recording appears on both sides. **Same signer on both sides**, so this measures how well
the model generalises to new recordings of a signer it has seen, not to a new signer.
Signer-independent numbers are in: **28.9 percent top-1 and 50.4 percent top-5 on signer 03, who is never in training, over 316 of the 502 signs**. The same-signer figures above (96.9 / 99.8) are memorisation-prone and must not be quoted as the product claim. Full split and per-sign breakdown: docs/EVAL_SIGNER_INDEPENDENT.md.

## Results

| Metric | Value |
|---|---|
| Validation top-1 | **85.3 percent** |
| Validation top-5 | **99.0 percent** |
| Train top-1 at best epoch | 90.1 percent |
| Parameters | about 1.1 M |
| Training time | 1.6 s per epoch, CPU, 2 cores |
| ONNX size | 12 KB |

These numbers are in the same range as published KArSL-502 results for pose-based models
(high 80s to low 90s), which is the expected sanity check for a pipeline that has been wired
up correctly. They are not a product claim: 65 classes, one signer.

## Architecture

LayerNorm over the 258 input features, two-layer bidirectional GRU (hidden 128), additive
attention pooling over time, dropout 0.2, linear head. Chosen because it trains in seconds on
a CPU, exports to ONNX without custom operators, and leaves room for the transformer upgrade
that continuous recognition needs.

## Known limits

1. 65 of 502 signs. The frame shards are sliced by sign, so covering all 502 needs roughly
   eight shards per signer.
2. One signer, and male. Published KArSL signers are all male, ages 30 to 40.
3. Isolated signs only. There is no segmentation and no sentence output.
4. Saudi Arabic Sign Language, not Egyptian. Egyptian signs differ; the pipeline transfers,
   the vocabulary does not.
5. No facial features yet, which matters for grammar (questions, negation) even in isolated
   signs.

## Ethical and licence notes

KArSL is free for research and needs the author's written permission for commercial use. The
model weights in this repository are trained on it, so the same restriction applies to them.
Do not ship these weights commercially without permission.
