# Onboarding adaptation: what a few unlabelled clips of the new signer are worth

`docs/SIGNER_SCALING.md` shows the held-out score is set by how many people the model trained on.
A new user cannot change that, but the product does have one thing a held-out test does not: the
user's own practice clips, recorded before they start signing for real. Those clips have no
labels. This file measures whether adapting on them helps.

Method (`ml/adapt.py`):

- Start from the trained 145-sign model, scored on a held-out signer it never saw.
- Split that signer's clips at random into a calibration set (unlabelled, used only for
  adaptation) and an evaluation set (scored once). The two sets are disjoint and the calibration
  set carries no labels.
- Two unsupervised methods. `tent` updates only the LayerNorm affine parameters to minimise
  prediction entropy on the calibration clips. `pseudolabel` predicts on the calibration clips,
  keeps predictions above 0.5 confidence, fine-tunes on those, and repeats once.
- The baseline is the same weights scored on the same evaluation clips before adaptation.

Held-out signer 02, 145 signs, 835 clips, three random splits for the 50-clip run:

| Calibration clips | Baseline top-1 | LayerNorm adaptation | Pseudo-label fine-tune |
|---|---|---|---|
| 50 | 50.1% | 50.8% | 45.5% |
| 50, 80 steps, lr 3e-3 | 49.8% | 50.8% | 45.9% |
| 100 | 50.4% | 51.6% | 44.7% |

Top-5 moves the same way: 77.3 to 79.3 percent in the 50-clip run.

## What it means

Entropy-based LayerNorm adaptation is a small, consistent gain: about +1 point on top-1, better on
top-5, positive in every split tested, and it costs one extra pass over clips the user was going
to record anyway. It is worth shipping as onboarding calibration, and it is worth nothing as a
route to the 80 to 85 percent target.

Pseudo-labelling makes things worse by 4 to 6 points. That is the expected failure mode: with two
training signers the model's confident mistakes on a new person are systematic, so training on them
reinforces exactly the wrong mapping. Do not ship it.

Neither method changes the conclusion in `docs/SIGNER_SCALING.md`. The gap to 80 to 85 percent is
signer coverage, and adaptation buys about one point of it.
