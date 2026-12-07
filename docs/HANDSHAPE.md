# Handshape features: what changed and what it bought

This is the shipped feature set as of model v0.3.0. The API accepts the base 258 landmarks and
builds this block internally, so clients did not have to change; the 258-feature v1 model is kept
in `models/v1/` for comparison.

The digits exposed the weakness. Signs 1 to 5 in KArSL are 0 to 4, they are static, and the
GRU classifier scored 0 percent on them for a signer it had never seen. The 258-number landmark
vector says where the hands are, but nothing about how the fingers are shaped, so on a sign with
almost no motion the model had only position to work with.

This adds finger geometry and measures what it buys. Everything below is the held-out signer 03,
who never appears in training.

## The new block

46 numbers appended to the existing 258, in `ml/handshape.py`:

| Columns | Contents | Count |
|---|---|---|
| 258:273 | Left hand: 5 fingers x (MCP, PIP, DIP) joint angles, radians | 15 |
| 273:277 | Left hand: fingertip-to-wrist distance over palm length, 4 fingers | 4 |
| 277:280 | Left hand: palm normal | 3 |
| 280:295 | Right hand: the same 15 angles | 15 |
| 295:299 | Right hand: the same 4 distances | 4 |
| 299:302 | Right hand: palm normal | 3 |
| 302:304 | One validity flag per hand (a missing hand is zeros plus flag 0) | 2 |

The angles are invariant to camera distance and to where the signer stands, because they are
angles. A missing hand is flagged rather than silently zero, which the v1 contract could not do.

Two further columns, 304:306, carry the normalisation mode marker, so a consumer can tell a
signer-normalised vector from a raw one.

## Results

Nine epochs for every row, same data, same split, so the comparison is like for like. The last
row is evaluated on 2,045 clips rather than 2,245, because 200 clips were spent on calibration.

| Model | Top-1 | Top-5 | Digits (1-5) | Signs 6-65 | Signs 227-316 | Signs 317-502 | Zero-hit signs |
|---|---|---|---|---|---|---|---|
| v1, 258 landmarks | 29.4% | 49.8% | 0.0% | 5.7% | 12.5% | 48.3% | 168 of 316 |
| **v2, + handshape** | **37.0%** | **60.5%** | **30.0%** | **22.1%** | **16.4%** | **54.7%** | **125 of 316** |
| v2 + per-signer normalisation | 35.5% | 60.1% | 37.8% | 28.4% | 20.2% | 47.1% | 134 of 316 |

Reading it:

- Handshape features are worth **7.6 points of top-1 and 10.7 points of top-5**, and they are
  the first thing that has ever moved the digit signs off zero (30 percent).
- Per-signer normalisation, with 200 calibration clips from the new signer, helps exactly the
  classes handshape was aimed at (digits 30 to 37.8 percent, signs 6-65 22.1 to 28.4, 227-316
  16.4 to 20.2) and costs the classes that already worked (317-502 drops 54.7 to 47.1). Net
  top-1 is slightly down, top-5 is flat.
- The obvious next move, not yet run: normalise the low-motion classes and leave the rest raw,
  or feed both raw and normalised blocks to the model and let it choose. Both are cheap now that
  the derived features are built from stored landmarks.

## Why this did not need the video re-extracted

The stored 258 numbers already contain every hand landmark, so the finger geometry is derived
from them in `ml/build_features_v2.py`. Rebuilding all 13,557 clips takes about 32 seconds
instead of the hours a video re-extraction would take, and the derived set is reproducible from
the committed code and the stored features.

Per-signer statistics are written to JSON (`models/signer_norm_stats_train.json` for the
training signers, and a signer-03 file used only for the calibration experiment), so serving can
apply exactly the transform training saw.

## Honest caveats

1. Calibration clips for the held-out signer are 200 clips of that same signer, held out from
   the evaluated set but still information about the person being tested. That is a few-shot
   calibration a real app can ask for at sign-up, not zero-shot generalisation. It is labelled
   as such wherever the number appears.
2. The palm normal is a geometric estimate from three landmarks, so it is noisy when the hand is
   edge-on to the camera.
3. Digits remain the hardest family even at 37.8 percent. Static handshape recognition wants more
   than angles: fingertip contact and relative finger positions matter for Arabic number signs.
4. Nothing here changes the bigger constraint: two training signers. The gap to a same-signer
   validation score of 98.99 percent is still mostly about people, not features.
