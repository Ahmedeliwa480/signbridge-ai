# What actually moves signer-independent accuracy

The number that matters is top-1 on a signer the model has never seen. On the 145-sign core
vocabulary it sits at 47 to 50 percent, and the target is 80 to 85. This file measures which
change moves that number, so the plan is built on evidence rather than hope.

All runs here use the same 306-feature contract (`docs/FEATURES.md`), the same 2-layer
bidirectional GRU with attention pooling, the same 8-frame clips, cosine learning rate, label
smoothing, and the same held-out vocabulary. The only thing that changes is what the model is
allowed to learn from. Model selection uses a validation split carved out of the *training*
signers; the held-out signer is scored once per run and never used to pick an epoch.

Reproduce with `ml/experiment_aug.py`; the JSON for every row is in `artifacts/exp_*`.

## Result 1: training signers dominate everything else

Core vocabulary, 145 signs, held out one signer at a time. "Signers" is how many people the model
trained on.

| Held-out signer | Training signers | Train clips | Test clips | Top-1 | Top-5 |
|---|---|---|---|---|---|
| 02 | 01 | 1,741 | 835 | 28.3% | 47.2% |
| 02 | 03 | 499 | 835 | 23.8% | 44.1% |
| 02 | 01 + 03 | 2,342 | 835 | 50.3% | 77.1% |
| 03 | 01 | 1,741 | 529 | 17.2% | 46.7% |
| 03 | 02 | 1,283 | 529 | 20.2% | 43.9% |
| 03 | 01 + 02 | 3,155 | 529 | 39.5% | 67.9% |

Averaged over the two held-out signers: one training signer gives about 22 percent, two give
about 45 percent. Going from one signer to two roughly doubles top-1, and the second signer is
worth far more than every modelling change measured below put together.

That table mixes augmentation settings between rows, so here is the same comparison with one
recipe throughout (hard augmentation, 30 epochs, two seeds per condition, held-out signer 02):

| Training signers | Seeds | Top-1 |
|---|---|---|
| 01 only | 2 | 26.5%, 28.6% |
| 03 only | 2 | 22.2%, 20.5% |
| 01 + 03 | 5 | mean 48.5%, sd 1.5 |

One signer lands at 20 to 29 percent, two land at 48.5. A margin of about 20 points against a
run-to-run spread of 1.5 to 3, which is why this is the one claim in this file that survives the
noise measurement in Result 4.

## Result 2: augmentation and ensembling help, but by single digits

Same held-out signer (02), same 145 signs, two training signers:

| Change | Top-1 | Top-5 |
|---|---|---|
| Baseline, 9 epochs, no augmentation (v0.3.0 shipped) | 47.7% | 73.3% |
| 40 epochs, time warp + dropout + rotation + scale + jitter | 50.3% | 77.1% |
| Same, twice the augmentation strength | 50.4% | 77.6% |
| Two seeds of the stronger augmentation, softmax averaged | 51.7% | 78.2% |

So, read at face value: longer training with augmentation is worth about +2.6 points,
doubling the augmentation strength nothing measurable, and a two-model ensemble another +1.4.
Read against the measured noise in Result 4, none of those differences are established. One
extra training signer is worth about 20 points, which is far outside the noise.

Training-signer validation accuracy in every one of these runs is 99 to 100 percent. The model is
not underfitting the people it has seen; it is memorising them. That is the whole problem.


## Result 3: inference-time averaging does not help, and the ensemble gain did not replicate

Same 145 signs, `ml/tta_eval.py`, which averages the prediction over five nearby 8-frame windows
and can also average several trained models.

Held-out signer 02, 835 test clips:

| Configuration | Top-1 | Top-5 |
|---|---|---|
| One model, one window | 50.4% | 77.6% |
| One model, averaged over 5 windows | 50.4% | 77.0% |
| Two models, one window each | 51.7% | 78.2% |
| Two models, averaged over 5 windows | 51.5% | 78.6% |

Held-out signer 03, 529 test clips, same recipe, two fresh seeds:

| Configuration | Top-1 | Top-5 |
|---|---|---|
| One model, one window | 43.3% | 68.6% |
| One model, averaged over 5 windows | 43.1% | 68.4% |
| Two models, one window each | 40.8% | 71.6% |
| Two models, averaged over 5 windows | 41.0% | 71.1% |

Time-shift averaging changes nothing on either signer, so it is not worth the extra inference
cost. The two-model ensemble gained 1.3 points on signer 02 and lost 2.5 on signer 03, so the
ensemble gain does not replicate and should not be claimed.

The same caution applies to the augmentation result above: the second seed of the same
configuration on held-out signer 03 scored 36.1 percent against 43.3 for the first, a 7-point
spread from the random seed alone. On 500 to 800 test clips, differences under about 4 points are
noise. The signer-count effect, worth 15 to 25 points, is far outside that. The augmentation and
ensembling effects are not.

## Result 4: the noise floor, measured with five seeds per configuration

Everything above was one seed per configuration. To know which differences are real, run the same
configuration five times and change nothing but the random seed. Same 145 signs, same features,
same 30 epochs, same augmentation.

| Held-out signer | Test clips | Seeds | Mean top-1 | Spread | Mean top-5 |
|---|---|---|---|---|---|
| 02 | 835 | 5 | 48.5% | 45.6 to 49.8, sd 1.5 | 76.2% |
| 03 | 529 | 5 | 38.8% | 36.1 to 43.3, sd 2.5 | 69.1% |

Pooled over both signers, the honest headline for this model on the 145-sign core vocabulary is
**43.6 percent top-1**, with a run-to-run spread of roughly 3 points and a 10-point difference
between which signer is held out.

What that does to the earlier results:

- The augmentation gain (+2.6) and the ensemble gain (+1.3) are inside the noise. Do not claim
  them, and do not spend inference budget on the ensemble for accuracy reasons alone.
- The earlier single-seed 50.3 percent on signer 02 was a good seed. The five-seed mean is 48.5.
  The published number should be the mean with its spread, not the best seed.
- The signer-count effect survives comfortably: 17 to 28 percent with one training signer against
  39 to 50 with two, measured on two different held-out people.

## Result 5: a classifier with no training does much worse, so the temporal model earns its place

The GRU memorises the training signers, so it was fair to ask whether a method that cannot memorise
people at all would do better on a new one. `ml/prototype.py` pools each clip into a fixed vector
(mean and standard deviation of every column over time), standardises with the training statistics,
and classifies by nearest class centroid. No gradients, no epochs.

Held-out signer 02, 145 signs, 835 clips:

| Method | Top-1 | Top-5 |
|---|---|---|
| Nearest centroid, training statistics | 30.5% | 50.5% |
| Nearest centroid, per-signer statistics | 27.0% | 45.4% |
| GRU, five-seed mean | 48.5% | 76.2% |

So the learned temporal model is worth about 18 points over the metric shortcut, and per-signer
standardisation does not rescue the shortcut. The complexity is justified; the problem is the
number of people in the training set, not the model family.

## Result 6: metric learning ties on top-1 and improves top-5 slightly

The softmax classifier is 99 to 100 percent accurate on its training signers, which is what
memorising people looks like. The most plausible single fix is to change the objective so that a
signer-specific shortcut earns nothing: a supervised contrastive loss that pulls clips of the same
sign together and pushes different signs apart, then nearest-class-prototype classification.
`ml/metric_learn.py` implements it with the same features, split and protocol.

Held-out signer 02, 145 signs, 835 clips, three seeds at 40 epochs:

| Method | Top-1 | Top-5 |
|---|---|---|
| Softmax GRU, five-seed mean | 48.5% | 76.2% |
| Contrastive embedding, three-seed mean | 48.3% | 78.8% |

Top-1 is a tie inside the noise. Top-5 is about 2.6 points better, which matters if the interface
offers the user a short list rather than a single guess, and the embedding also gives a natural
distance for "this looks unlike anything I know", which is what the abstain gate needs. It is not a
route to 80 to 85 percent either.

## What this means for the 80 to 85 percent target

Each additional training signer has been worth roughly +15 to +22 points so far, and the curve has
to flatten: the gains cannot keep doubling. A cautious reading, and this is a projection, not a
measurement, is that the target needs something like 5 to 8 recorded signers rather than 2 or 3,
and that no model change closes the gap on its own.

The honest statement for the roadmap: 80 to 85 percent is a signer-coverage target. It is reached
by recording people, not by tuning the network, and it can only be claimed after those people's
clips exist and a held-out signer is scored on them.

Concretely, the next measurements to run, in order:

1. Record signers 04 and 05 on the core vocabulary with `web/record.html` (the tool is built and
   documented in `docs/RECORDING.md`), five or more repetitions per sign.
2. Train on 01, 02, 03 plus 04, hold out 05, and score. That is the first run that can move the
   headline number past 60 percent, and it is the run the projection above is tested against.
3. Repeat the signer-count curve as signers arrive, and publish the curve rather than a single
   number.

Until then the published held-out figure is 48.5 percent top-1 on signer 02 and 38.8 percent on
signer 03 for the core vocabulary (five seeds each, spread about 3 points), 43.6 percent pooled,
and 33.1 percent for the full 502-sign vocabulary. Every one of them is labelled with its
signer and split.
