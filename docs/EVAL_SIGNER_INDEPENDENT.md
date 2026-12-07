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
| Held-out signer 03 (signer-independent) | **28.9%** | **50.4%** |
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

Signs 1-5 score 0% top-1 on signer 03. Checked so far:

- Not a label mismatch. Recording ids increment correctly with sign id, and every sign has its 10 clips.
- Not a landmark or detection failure. Motion magnitude and source frame counts are normal.
- It is systematic, not noise. All ten clips of signs 1, 2 and 3 predict the same wrong class (428);
  sign 4 predicts 22 in 8 of 10 clips. A single confident wrong answer repeated across clips means
  the test clips cluster with some other training class, not that they are unrecognisable.

Leading explanation, not yet confirmed by experiment: signs 1-65 are the only classes that also
have the extra signer-01 clips (2,756 clips, about 42 per sign, from the earlier 65-sign model).
Those outnumber the shard clips roughly two to one and pull the decision boundary for exactly
those classes towards one signer's style. The fix to test is retraining without that set, and
re-running this evaluation.

## How to reproduce

```
python3 ml/train.py --pose-dir <dir of training .npz> --out-dir artifacts --epochs 11
python3 ml/evaluate.py --weights artifacts/sign_gru.pt --test-dir <dir of signer 03 .npz> \
    --out artifacts/eval_signer_independent.json
```

Raw per-class results are in `artifacts/eval_signer_independent.json` locally; the summary lives in
`models/eval_signer_independent.json`.
