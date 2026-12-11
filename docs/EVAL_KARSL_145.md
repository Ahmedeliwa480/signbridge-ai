# KArSL 145-sign baseline (first measurement)

Measured on the 725-clip, 145-sign set built from the KArSL frame mirror: five takes per
sign, signers 01, 02 and 03. Nothing here is a production claim. The live model in
`models/` is untouched, and the 25-repetition collection is not part of this.

## Feature extractor

The repo's existing one, unchanged: `ml/extract_landmarks.py::frame_features`, 258 numbers
per frame (pose 33x(x,y,z,visibility) = 132, left hand 21x3 = 63, right hand 21x3 = 63),
shoulder-normalised. Frames are read by `extract_video_landmarks.read_frames` at 16 evenly
spaced frames per clip, then resampled to 8 frames for training (the serving contract).
`ml/extract_karsl145.py` is only a labelling wrapper: this dataset names clips
`<gloss>_01.mp4` and carries the signer in metadata.csv, so the signer could not come from
the filename as the ASL path assumes.

## Model and training

`SignGRU` from `ml/train.py`, unchanged: LayerNorm, 2-layer bidirectional GRU (hidden 128),
attention pooling over time, linear head. AdamW, cosine schedule, 60 epochs, label
smoothing 0.05, batch 64, no validation-based checkpoint selection, so the test set never
picks the model. One CPU core, 2 GB RAM, torch 2.5.1+cpu.

## The two numbers

| Split | Top-1 | Top-5 | Train | Test |
|---|---|---|---|---|
| A. Stratified random by clip (**inflated**) | **85.5%** +/- 2.8 | **92.6%** +/- 0.9 | 580 clips, 145 classes | 145 clips, 145 classes |
| B. Hold out signer 03 (primary) | **27.5%** +/- 1.2 | **47.7%** +/- 2.5 | 269 clips, 94 classes | 201 clips, 70 classes |
| B. Hold out signer 01 | **19.6%** +/- 0.7 | **34.9%** +/- 1.9 | 549 clips, 135 classes | 126 clips, 64 classes |
| B. Hold out signer 02 | **12.8%** +/- 1.8 | **40.2%** +/- 1.2 | 632 clips, 142 classes | 78 clips, 47 classes |

Mean over the three signer folds: top-1 20.0%, top-5 40.9%. Chance is 1.06% (holdout 03),
0.74% (holdout 01), 0.7% (holdout 02).

**Split A is inflated and must not be quoted as the accuracy.** Every class has four clips
in training from the same three people whose fifth clip is being scored, and 63% of the
clips are signer 03. The 58.1-point gap between A and B is the memorisation effect the
project already documents on the 502-sign set.

### Why the signer-independent folds differ from each other

Signer 03 signs 456 of the 725 clips, and **51 of the 145 classes are signed only by 03**.
Holding 03 out therefore leaves 94 classes with any training clips, and 255 of her clips
are unscorable because their class never appears in training. Holding out 01 or 02 leaves
much larger training sets but far fewer test clips. The three folds are three different
questions, which is why the range is reported rather than one number.

## Worst classes (holdout 03, mean over 5 seeds)

| KArSL id | Gloss | Clips | Top-1 | Top-5 |
|---|---|---|---|---|
| 1 | 0 | 4 | 0.0% | 0.0% |
| 2 | 1 | 3 | 0.0% | 7.0% |
| 116 | ألم | 4 | 0.0% | 60.0% |
| 289 | أهلا وسهلاً | 4 | 0.0% | 40.0% |
| 255 | تعب | 4 | 0.0% | 20.0% |
| 194 | جد | 4 | 0.0% | 5.0% |
| 281 | داخل | 4 | 0.0% | 45.0% |
| 327 | دورة مياه (حمام) | 4 | 0.0% | 0.0% |
| 316 | سكين | 4 | 0.0% | 5.0% |
| 203 | شاب | 4 | 0.0% | 55.0% |
| 496 | صيدلي | 4 | 0.0% | 30.0% |
| 100 | صيدلية | 4 | 0.0% | 0.0% |

41 of 70 test classes have zero top-1 hits in every seed. The distribution is not flat:
a minority of classes carry most of the accuracy and the rest are at or near zero.

## Do the sub-2-second clips hurt?

457 of 725 clips are under 2 s (median 1.8 s, min 0.933 s). In holdout 03, top-1 on
under-2 s clips ranges 23.6% to 29.9% across seeds and on over-2 s clips 18.2% to 31.8%.
There is no consistent penalty, and the short clips are not the problem this data has.
The comparison is not controlled: the two buckets differ in class mix and signer mix, and
every clip is resampled to 8 frames, so a 0.9 s clip and a 4.2 s clip reach the model as
the same tensor shape. Duration is not a clean variable here.

## What the numbers do not support

- Not a production model, and not the product's accuracy. 145 of 502 signs, three signers,
  725 clips, v1 258-dim features only (no handshape block, no per-signer normalisation).
- Not comparable to the 37.0% / 60.5% in `docs/EVAL_SIGNER_INDEPENDENT.md`: that is 502
  signs, 13,557 training clips, handshape features. Different vocabulary, different data.
- "Signer-independent" here rests on one held-out person per fold. With three signers the
  variance between people cannot be estimated; a fourth signer could move this a lot.
- Nothing about the 25-repetition collection, nothing about continuous signing, nothing
  about the app.

## Feature coverage on this data

Pose is found in 100% of frames. A hand is found in 84.5% of frames in the left slot and
51.8% in the right slot; 277 clips never show a second hand at all and 1 clip has no
hand. That is the data, not the extractor: many KArSL signs are one-handed, and the
256x256 chest crop cuts the resting hand out of frame, so its slot is zero-filled. About
half the frames therefore carry pose plus one hand, not pose plus two.

## Reproduce

```bash
python3 ml/extract_karsl145.py --manifest manifest.csv --out pose --frames 16
python3 ml/train_karsl145.py --pose-dir pose --out-dir artifacts/karsl145_A --protocols A --epochs 60 --seeds 3
python3 ml/train_karsl145.py --pose-dir pose --out-dir artifacts/karsl145_B03 --protocols B --signers 03 --epochs 60 --seeds 5
```

Timing on 1 CPU core: extraction 725 clips x 16 frames about 8.5 minutes; one 60-epoch
training run 12 s (269 clips) to 26 s (632 clips); every number above in under 8 minutes
of training across all seeds and folds.
