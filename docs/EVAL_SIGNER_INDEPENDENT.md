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
  sign 4 predicts 22 in 8 of 10 clips. Sign 1 still reaches the top-5 in all ten clips, so the
  model has the right answer nearby and ranks one wrong sign above it.

First hypothesis, tested and refuted. Signs 1-65 were the only classes carrying the extra
signer-01 clips (2,756 clips, about 42 per sign, from the earlier 65-sign model), so those
classes were suspected of being pulled towards one signer's style. I retrained without that set
(10,801 clips, signers 01 and 02 only, 11 epochs) and re-ran this evaluation:

| Training set | Signer-independent top-1 | Top-5 | Signs 1-5 | Signs 6-65 | Signs 317-502 | Signs with zero hits |
|---|---|---|---|---|---|---|
| With the extra signer-01 clips (13,557) | 28.9% | 50.4% | 0.0% | 7.3% | 46.9% | 170 |
| Without them (10,801) | 28.7% | 47.8% | 0.0% | 5.1% | 46.3% | 161 |

Dropping the extra clips changed nothing on signs 1-65, so that explanation is wrong and the
model card no longer claims it. What is left is a real question, not a settled one: either
signer 03 performs the low-numbered signs in a way the model has never seen, or those clips are
labelled differently from how signers 01 and 02 were labelled. Settling it needs a human to
watch a few signer-03 clips of signs 1-5 next to the same signs from signer 01, which is a
five-minute check for someone who knows the language and cannot be done from landmarks alone.
Until then, no per-sign claim for signs 1-65 should be quoted.

## How to reproduce

```
python3 ml/train.py --pose-dir <dir of training .npz> --out-dir artifacts --epochs 11
python3 ml/evaluate.py --weights artifacts/sign_gru.pt --test-dir <dir of signer 03 .npz> \
    --out artifacts/eval_signer_independent.json
```

Raw per-class results are in `artifacts/eval_signer_independent.json` locally; the summary lives in
`models/eval_signer_independent.json`.
