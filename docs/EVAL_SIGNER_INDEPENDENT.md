# Signer-independent evaluation

This is the number the project should be judged on. Everything else in the docs that quotes a
higher figure is same-signer validation and is labelled as such.

## The split

| | |
|---|---|
| Vocabulary | 502 KArSL signs (full vocabulary, every class present in training) |
| Training signers | 01 and 02 only |
| Held-out signer | 03, never seen in training |
| Training clips | 13,557 (all 502 signs; min 20 clips per sign, median 20, max 94) |
| Test clips | 2245 (signer 03) |
| Test classes | 316 of 502 signs (median 8 clips per sign) |
| Model | 2-layer bidirectional GRU + attention over 258-dim MediaPipe landmarks, 8 frames per clip, 502-way head, 11 epochs |
| Internal split (reported for context only) | 11578 train / 1979 val clips, same signers on both sides |

Signer 03's shards do not cover the whole vocabulary, so the headline is measured on
316 of the 502 signs. It is a signer-independent number on a subset, not a
full-vocabulary claim.

## Results

| Measure | Top-1 | Top-5 |
|---|---|---|
| Held-out signer 03 (signer-independent), shipped v0.3 with handshape features | **37.0%** | **60.5%** |
| Same-signer validation, signers 01/02 (memorisation-prone) | 96.9% | 99.8% |

The 68.0-point gap is the finding. The model largely
learns how two particular people sign, not the signs themselves. Two training signers is the
ceiling here, and it is a data problem before it is a model problem.

## Where the accuracy actually sits

Accuracy is not uniform across the vocabulary. On signer 03:

| Sign range | Classes tested | Clips | Top-1 |
|---|---|---|---|
| 1-5 | 5 | 50 | 0.0% |
| 6-65 | 34 | 331 | 7.3% |
| 227-316 | 90 | 720 | 12.4% |
| 317-502 | 186 | 1,141 | 46.9% |

170 of the 316 tested classes have zero top-1 hits. Any per-sign claim needs this table next to it.

### The signs 1-65 problem, checked

Signs 1-5 score 0% top-1 on signer 03. What they are, and what was ruled out:

**They are the digits.** Signs 1 to 5 in KArSL are 0, 1, 2, 3 and 4. That single fact explains
most of the gap, and none of the docs said it before.

- Not a label mismatch. Recording ids increment correctly with sign id, every sign has its 10 clips.
- Not a landmark or detection failure. Source frame counts and landmark coverage are normal.
- Not an outlier performance by signer 03. Her digit clips sit as close to signer 01's clips
  (mean feature distance 6.97) as signer 02's do (8.02), so the clips look like the right signs.
- Not the extra signer-01 clips. Retraining without them changed nothing on these signs.

| Training set | Signer-independent top-1 | Top-5 | Signs 1-5 | Signs 6-65 | Signs 317-502 | Zero-hit signs |
|---|---|---|---|---|---|---|
| With the extra signer-01 clips (13,557) | 28.9% | 50.4% | 0.0% | 7.3% | 46.9% | 170 |
| Without them (10,801) | 28.7% | 47.8% | 0.0% | 5.1% | 46.3% | 161 |

**The mechanism is that digits barely move.** Mean frame-to-frame landmark change is 0.023 for
signer 03's digit clips and 0.029 for signer 01's, against 0.152 for ordinary signs: about six
times less motion. A GRU that pools over time has almost nothing to pool, so the decision rests
on hand shape and resting position alone, and signer 03's digits carry 21% less motion than
signer 01's on top of a different resting hand pose. The model answers confidently and wrongly:
all ten clips of signs 1, 2 and 3 pick sign 428, and sign 1 still reaches the top-5 in all ten.

So it is not a data bug and not a broken label. It is static handshape recognition, which this
feature set and this architecture are weak at, and it is the first thing a handshape-focused
feature (finger joint angles relative to the palm) and per-signer normalisation should fix.
Until that is built and measured, no per-sign claim for signs 1-65 should be quoted.

### What fixed part of it: handshape features

Adding finger joint angles relative to the palm, fingertip distances and the palm normal (46
numbers per frame, `docs/HANDSHAPE.md`) lifted the held-out signer from 29.4 to 37.0 percent
top-1 at matched epochs, and signs 1-5 from 0 to 30 percent. Signs 6-65 went from 5.7 to 22.1
percent. The signs are still the hardest family in the vocabulary; they are no longer broken.

## How to reproduce

```
python3 ml/train.py --pose-dir <dir of training .npz> --out-dir artifacts --epochs 11
python3 ml/evaluate.py --weights artifacts/sign_gru.pt --test-dir <dir of signer 03 .npz> \
    --out artifacts/eval_signer_independent.json
```

Raw per-class results are in `artifacts/eval_signer_independent.json` locally; the summary lives in
`models/eval_signer_independent.json`.
