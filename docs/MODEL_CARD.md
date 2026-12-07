# Model card: SignBridge isolated sign classifier v0.2

## What it is

A GRU sequence classifier that reads 8 frames of pose and hand landmarks and returns ranked
Arabic glosses from a 502-sign vocabulary. It is the recognition core of the product, not the
production model: it handles isolated signs, not sentences.

## Training data

- KArSL-502, RGB frame mirror `sondosafify/KArSL-502` on Hugging Face.
- All 502 signs. Signers 01 and 02 only, 13,557 clips across 18 extracted shards.
- Every sign has at least 20 training clips; median 20, maximum 94.
- 8 frames sampled evenly per clip, MediaPipe pose (33 landmarks) plus both hands
  (21 landmarks each), 258 features per frame, normalised by the shoulder midpoint and
  shoulder width so camera distance and signer position do not matter.

## Split

Two different splits, and they answer different questions.

| Split | Clips | What it measures |
|---|---|---|
| Internal validation, signers 01 and 02 on both sides, held out by recording id | 11,578 train / 1,979 validation | Can the model tell signs apart for people it has already seen? |
| Signer-independent test, signer 03 never seen in training | 2,245 clips, 316 of the 502 signs | Can it recognise a person it has never seen? |

Signer 03's shards do not cover the whole vocabulary, so the signer-independent number is on
316 signs, not 502. That is stated everywhere the number appears.

## Results

| Metric | Value |
|---|---|
| **Signer-independent top-1 (signer 03, 316 signs)** | **28.9 percent** |
| **Signer-independent top-5 (signer 03, 316 signs)** | **50.4 percent** |
| Same-signer validation top-1 | 96.9 percent |
| Same-signer validation top-5 | 99.8 percent |
| Epochs | 11 |
| Training time | about 8 s per epoch, CPU, 2 cores |
| Parameters | about 1.2 M |
| ONNX size | 12 KB graph plus a 2.9 MB external weights file |

The 96.9 percent figure is the memorisation-prone one: the same two people appear on both
sides of that split, so it mostly shows the model learned how those two people sign. It is not
the product claim and must not be quoted as one. The product claim is the held-out signer
number.

Accuracy is not uniform across the vocabulary. On signer 03, top-1 is 0 percent for signs 1-5,
7.3 percent for signs 6-65, 12.4 percent for signs 227-316 and 46.9 percent for signs 317-502.
170 of the 316 tested signs score zero. The signs 1-65 problem and what has been checked so far
are written up in `docs/EVAL_SIGNER_INDEPENDENT.md`.

## v2 experiment: handshape features

The digits (signs 1-5, which are 0-4) fail on a new signer because they are static, so the model
has only hand position to work with. Adding 46 finger-geometry numbers per frame, derived from
the stored landmarks, moves the held-out signer from 29.4 to 37.0 percent top-1 and 49.8 to 60.5
percent top-5 at matched epochs, and takes the digits from 0 to 30 percent. Per-signer
normalisation on top of that helps the low-motion classes and costs the high-motion ones, netting
slightly lower overall. Full table, layout and caveats: `docs/HANDSHAPE.md`.

v2 is now the default shipped model in `models/` (306 features per frame, `feat_dim` in the
metadata). The API still accepts the 258-landmark contract and builds the handshape block itself,
so nothing that already spoke v1 had to change. The v1 model is kept under `models/v1/` for
comparison.

## Where the held-out number actually goes

The headline above is the full 502-sign vocabulary. Narrowing to the 145-sign core vocabulary
lifts the held-out signer to 47.7 percent top-1 and 73.3 percent top-5, and longer training with
time-warp, rotation, scale and jitter augmentation takes it to about 50 percent, with a two-model
ensemble reaching 51.7 percent on one held-out signer and losing 2.5 points on the other, which is
inside the noise on test sets this size. All of that is measured on one signer at a time, with the held-out
signer never used to choose an epoch.

The number is capped by training signer count, and the cap is measured: with one training signer
the held-out person scores 17 to 28 percent, with two they score 39 to 50 percent, on the same 145
signs and the same model. Every modelling change tested together was worth about 4 points; one
extra training signer was worth about 20. Training-signer validation accuracy is 99 to 100 percent
in all of these runs, so the failure is memorisation of the people in the training set, not
underfitting. Numbers, splits and reproduction commands: `docs/SIGNER_SCALING.md`.

With five seeds per configuration the mean is 48.5 percent on held-out signer 02 (spread 45.6 to
49.8) and 38.8 percent on signer 03 (spread 36.1 to 43.3), so the honest headline for the core
vocabulary is 43.6 percent pooled, not the best single run.

The model also reports a confidence and an abstain flag, and the app is meant to ask for a repeat
when it is unsure. That changes what can be promised: at the shipped threshold the model answers
about 37 percent of core-vocabulary clips at roughly 80 percent precision, and about 16 percent of
full-vocabulary clips at the same precision (`docs/SELECTIVE.md`). A raw 80 percent on every
attempt is not what this card claims.

Consequence for anyone reading this card: 80 to 85 percent is not reachable with two training
signers, and no published number here should be read as if it were.

## Architecture

LayerNorm over the 258 input features, two-layer bidirectional GRU (hidden 128), additive
attention pooling over time, dropout 0.2, linear head. Chosen because it trains in seconds on
a CPU, exports to ONNX without custom operators, and leaves room for the transformer upgrade
that continuous recognition needs.

## Known limits

1. Two training signers, both male. With two signers the model learns a lot of personal style,
   which is what the 68-point gap between the two splits shows. This is a data problem before
   it is a model problem.
2. 316 of 502 signs are measured signer-independently, because the signer-03 shards do not
   cover the rest.
3. Signs 1-65 score near zero on a new signer, and signs 1-5 are the digits 0 to 4. Digits are
   static signs with about six times less motion than the rest of the vocabulary, so a GRU that
   pools over time has almost no signal to use and leans on hand shape and resting position
   alone. Two other explanations were tested and are wrong: the extra signer-01 clips for those
   classes (retraining without them changed nothing) and an idiosyncratic performance by signer
   03 (her digit clips sit as close to signer 01's as signer 02's do). The fix is a
   handshape-focused feature, not more clips. See `docs/EVAL_SIGNER_INDEPENDENT.md`.
4. Isolated signs only. There is no segmentation and no sentence output.
5. Saudi Arabic Sign Language, not Egyptian. Egyptian signs differ; the pipeline transfers,
   the vocabulary does not.
6. No facial features yet, which matters for grammar (questions, negation) even in isolated
   signs.

## Ethical and licence notes

KArSL is free for research and needs the author's written permission for commercial use. The
model weights in this repository are trained on it, so the same restriction applies to them.
Do not ship these weights commercially without permission.
