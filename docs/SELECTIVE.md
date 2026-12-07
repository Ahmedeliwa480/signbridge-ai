# Selective prediction: the accuracy promise the app can actually keep

Raw top-1 on a signer the model has never seen is about 44 percent on the 145-sign core
vocabulary. That number is the wrong thing to put in front of a deaf user, and it is also not the
choice the product has to make. The app can ask for a repeat. A confident wrong sign is worse than
"not sure, one more time", so the useful question is: **when the app does answer, how often is it
right, and how often does it get to answer?**

`ml/selective.py` measures that on the held-out signers, using five saved models per signer
trained on the other two. Confidence is the top softmax probability averaged over the five models;
clips are answered in order of confidence.

| Held-out signer | Raw top-1 (all clips) | Precision 80% | Precision 85% | Precision 90% |
|---|---|---|---|---|
| 02 (835 clips) | 53.5% | answers 36.9% of clips | answers 31.6% | answers 21.1% |
| 03 (529 clips) | 40.5% | answers 26.3% of clips | answers 21.0% | not reachable |

Read the first row as: with five models averaged, the app is right about half the time on every
attempt, and if it only answers when it is confident it is right 80 percent of the time on the
third of attempts it answers, asking for a repeat on the rest.

Two things follow.

1. **The 80 to 85 percent target is reachable today as a selective promise, not as a raw accuracy.**
   "Right four times in five when it answers, and it tells you when it is unsure" is honest, and it
   is what a user can actually rely on. A raw 80 percent on every attempt is not reachable with two
   training signers (`docs/SIGNER_SCALING.md`).
2. **The confidence gate is not optional.** Any interface that shows a sign without a confidence
   signal is promising the 40 to 53 percent number to someone who cannot check it.


## The shipped 502-sign model against the 145-sign core vocabulary

Same measurement on the model that is actually in `models/` today (502 signs, trained on signers
01 and 02, held out signer 03, 2,245 clips), so the two can be compared on the same footing:

| Model | Raw top-1 | Answers at 80% precision | At 85% | At 90% |
|---|---|---|---|---|
| Shipped, 502 signs | 37.0% | 15.8% of clips | 10.5% | 5.3% |
| Core vocabulary, 145 signs | 40.5 to 53.5% | 26.3 to 36.9% | 21.0 to 31.6% | 0 to 21.1% |

Restricting the vocabulary roughly doubles how often the app can answer while keeping the same
promise about being right. That is a product decision, not a model one: fewer signs, more of them
answered correctly, and the missing signs become "not sure, repeat" rather than a wrong guess.

## Implemented

The gate is in the serving code, not just in this document. `services/api/inference.py` returns
`confidence`, `margin`, `abstain_threshold` and `abstain` on every recognition, and both
`/v1/recognize/landmarks` and `/v1/recognize/video` pass them through. The default threshold is 0.5,
recorded in `models/model_meta.json` with the curve it came from, and a deployment can override it
with `SIGNBRIDGE_ABSTAIN_THRESHOLD` or per request. `tests/test_confidence.py` pins the contract:
landmarks with no pose must abstain instead of returning a confident guess, and the CI model job
runs it.

## Caveats worth keeping

- The threshold has to be calibrated on real users, not on the held-out signer. What counts as
  "confident" will drift with camera, lighting and signing speed.
- Coverage of a quarter to a third of attempts is a poor experience for the remaining clips. The
  fix is more signers, not a better gate.
- Averaging five models adds about 5 points on signer 02 and about 1.7 on signer 03 over the mean
  single model. The signer-03 gain is inside the seed noise, so the ensemble is worth using because
  it also sharpens the confidence signal, not because the raw gain is established.
- The 90 percent precision column shows the ceiling: on signer 03 the model never reaches 90
  percent precision even on its most confident clips. Do not promise 90.
