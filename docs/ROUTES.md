# The routes that do not need a new signer, each with its measured number

Every option here was measured on a signer the model never trained on, with the same 306-feature
contract and the same protocol as `docs/SIGNER_SCALING.md`. The noise floor established there is
the bar: on 500 to 800 test clips the run-to-run spread is 1.5 to 3 points, so a difference under
about 4 points is not evidence.

Baseline for comparison, 145-sign core vocabulary, hard augmentation, 30 epochs, five seeds:
**48.5% top-1 / 76.2% top-5 on held-out signer 02**, **38.8% / 69.1% on held-out signer 03**,
pooled 43.6% top-1.

## Option 1: ship the core vocabulary and call the 502 experimental

| | Measured |
|---|---|
| Raw top-1 | 48.5% (signer 02), 38.8% (signer 03), pooled 43.6% |
| At 80% precision, clips answered | 36.9% (signer 02), 26.3% (signer 03) |
| Cost | the 357 signs outside the core set must abstain; one retrain, no new architecture |
| Touches the base model | yes: vocabulary change and a retrain |

This is the only route that moved the number by more than the noise without new people: narrowing
from 502 to 145 signs took the full-vocabulary 37.0% to 43.6% pooled, and roughly doubled how often
the app can answer at a fixed precision (`docs/SELECTIVE.md`).

## Option 2: change the training objective to a contrastive embedding

| | Signer 02 | Signer 03 |
|---|---|---|
| Top-1 | 48.3% (three seeds) | 39.7% (two seeds) |
| Top-5 | 78.8% | 76.1% |
| Baseline top-5 | 76.2% | 69.1% |

Top-1 is a tie on both signers. Top-5 improves by 2.6 points on one and 7.0 on the other, which is
outside the noise. It costs a different training objective (supervised contrastive loss plus
nearest-prototype classification, `ml/metric_learn.py`) and it gives a distance that is a natural
signal for "this is unlike anything I know", which the abstain gate wants. It does not help top-1.

## Option 3: per-user calibration at onboarding

| | Signer 02 | Signer 03 |
|---|---|---|
| Unlabelled clips used | 50 | 100 | 50 | 100 |
| Top-1 before | 50.1% | 50.4% | 38.4% | 37.8% |
| Top-1 after | 50.8% | 51.6% | 37.7% | 37.1% |

It helped one signer by about a point and hurt the other by about 0.7. Inside the noise in both
directions, so it is not established. The cost is low (one extra pass over clips the user records
anyway), but it should not be presented as a gain until it replicates.

Pseudo-labelling on the user's own confident predictions, the other half of that experiment, costs
4 to 6 points on both signers. Do not ship it.

## Option 4: self-supervised pretraining on unlabelled KArSL clips

Encoder pretrained with a contrastive objective on landmark clips with no labels, then fine-tuned
on the training signers' labels. Two variants, because they support different claims:

| Variant | Pretrained on | Held-out 03 top-1 | Top-5 |
|---|---|---|---|
| Fair: no clip of the test signer | signers 01, 02 | 39.1% (2 seeds) | 70.3% |
| Transductive, 13 epochs | all three signers | 39.0% (2 seeds) | 70.9% |
| Transductive, 30 epochs | all three signers | 39.6% (2 seeds) | 67.5% |
| Baseline | labels only | 38.8% (5 seeds) | 69.1% |

None of the variants clears the noise floor on top-1. The transductive variant is the one that
matches deployment (the app collects the user's clips anyway), and it still does not move the
number. This route costs a pretraining pipeline and buys nothing measurable.

## Option 5: a five-model ensemble

Raw top-1 rises from 48.5% to 53.5% on signer 02 but only from 38.8% to 40.5% on signer 03, and
the two-model version of the same idea lost points on signer 03. Five times the inference cost for
a gain that is partly noise. It does sharpen the confidence signal used by the abstain gate.

## What the numbers say

Only two things clear the noise: narrowing the vocabulary (large) and the contrastive objective's
top-5 gain (moderate). Everything else measured tonight is inside it, including two routes that
sounded most promising, self-supervised pretraining and onboarding calibration.

The staged claim that is defensible today, without a new signer and without any option Ahmed has
not chosen: the app answers the 145-sign core vocabulary at about 44% raw top-1 on an unseen
signer, and at 80% precision on roughly a third of attempts when it is allowed to ask for a repeat.
The full 502-sign model is experimental at 37.0% and should be labelled that way in the app.
