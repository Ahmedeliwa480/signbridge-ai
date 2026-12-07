# Core vocabulary stage: what a curated 145-sign set actually buys

The target from the product owner is 80 to 85 percent signer-independent top-1, with 90 percent
as the stretch. This stage asks whether narrowing the vocabulary to the signs people need most
gets there. It does not. It helps, and the size of the help is measured below.

## The set

145 signs in `models/core_vocabulary.json`, chosen by category before any accuracy was measured,
so it is not filtered by what the model happens to do well: numbers, clinical terms, body, daily
actions, people, qualities, positions, social phrases, jobs. The Arabic alphabet (signs 32-70)
is excluded on purpose: it is fingerspelling, a separate capability, and it would swamp the set
with 39 static classes.

## A coverage problem found before measuring

KArSL's held-out shards do not cover the whole vocabulary:

| Held-out signer | Signs in the held-out shards | Core signs covered |
|---|---|---|
| 03 (test-00004, test-00005) | 316 of 502 | 69 of 145 |
| 02 (test-00002, test-00003) | 368 of 502 | 105 of 145 |

The signs missing from signer 03's shards are mostly the high-utility clinical vocabulary, which
is exactly what the core set is for. That is why signer 02's held-out shards were ingested: they
cover 105 of the 145 core signs.

## Results

All on a held-out signer, never seen in training, with the v2 handshape features.

| Model | Held-out signer | Signs in the closed set | Test clips | Top-1 | Top-5 |
|---|---|---|---|---|---|
| Full vocabulary, trained on 01+02 | 03 | 316 | 2,245 | 37.0% | 60.5% |
| Full vocabulary, trained on 01+03 | 02 | 368 | 2,508 | 33.1% | 60.4% |
| Full 502-way, scored only on the core signs | 02 | 105 | 835 | 36.2% | 61.3% |
| **Closed set of the 145 core signs** | **02** | **105** | **835** | **47.7%** | **73.3%** |

Three things this settles:

1. **The 37 percent is not a signer-03 artefact.** Holding out signer 02 instead, and training on
   01+03, gives 33.1 percent top-1 and 60.4 percent top-5. The two held-out signers agree within
   four points, so the number is about the model and the data, not about one person.
2. **Narrowing the vocabulary is worth about 11 points** (36.2 to 47.7), because the classifier
   stops competing against 397 signs it will never be asked about.
3. **It is still 32 points short of the 80 percent target.** A curated vocabulary alone does not
   get there, and saying otherwise would be dressing up a 47.7 as a win.

## Accuracy against vocabulary size

Same recipe each time, closed set, signer 02 held out, trained on signers 01 and 03:

| Closed set | Signs trained | Signs actually in the held-out shards | Test clips | Top-1 | Top-5 |
|---|---|---|---|---|---|
| numbers + clinical | 45 | 9 | 71 | 74.7% | 98.6% |
| + body, actions, people | 85 | 45 | 359 | 51.0% | 74.4% |
| full core set | 145 | 105 | 835 | 47.7% | 73.3% |

Read the 45-sign row with suspicion: signer 02's held-out shards contain only 9 of those 45
signs, so that 74.7 percent is 71 clips over 9 classes and it is not a product number. The
honest comparison is 85 signs at 51.0 percent against 145 signs at 47.7 percent, which says
vocabulary size is worth a few points, not thirty.

One encouraging detail: at 85 signs the top-5 is 74.4 percent while top-1 is 51.0. The model
usually has the right answer nearby, so a better confidence model and a "did you mean" step could
carry real product value even at this accuracy.

## What that means for the plan

The remaining gap is signer coverage and temporal modelling, in that order:

- Two training signers per class, about 20 to 40 clips each, is not enough for a new person. The
  recording page for new signers is the lever, not a later nicety.
- The GRU pools over 8 frames. Dynamic signs need a better temporal model, and the static signs
  (digits, letters) need the handshape work to go further: fingertip contact and relative finger
  positions, not just joint angles.
- Per-signer calibration helped the low-motion classes and cost the high-motion ones, so it needs
  to be conditional rather than global.

Next measurement, in progress: accuracy as a function of vocabulary size (the same nested
categories at 45, 86 and 145 signs), so the product decision about how many signs to launch with
rests on a number instead of a guess.

## Reproduce

```
python3 ml/build_features_v2.py --src <clips> --dst <out> --mode raw
python3 ml/train.py --pose-dir <out> --out-dir artifacts/x --epochs 20
python3 ml/evaluate.py --weights artifacts/x/sign_gru.pt --test-dir <held-out out> \
    --out artifacts/x/eval.json
```

Raw results: `models/eval_signer02_full_vocab.json`, `models/eval_core145_signer02.json`.
