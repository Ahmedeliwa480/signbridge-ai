# Feature contract: 258 numbers per frame

Training and serving must produce byte-identical features for the same frame. This file is the
contract; `ml/extract_landmarks.py` and `services/api/video.py` both implement it.

## Layout

| Slice | Contents | Count |
|---|---|---|
| 0:132 | Pose: 33 landmarks x (x, y, z, visibility) | 132 |
| 132:195 | Left hand: 21 landmarks x (x, y, z) | 63 |
| 195:258 | Right hand: 21 landmarks x (x, y, z) | 63 |

Total 258 float32.

## v2 extension (optional, 306 numbers)

`ml/handshape.py` appends 46 numbers derived from the same landmarks: 15 finger joint angles per
hand, 4 fingertip-to-wrist distances per hand, 3 palm-normal terms per hand, and one validity
flag per hand. Two further columns mark whether per-signer normalisation was applied. The first
258 columns keep the layout above, so v1 consumers keep working. Layout table and measurements:
`docs/HANDSHAPE.md`.

## Normalisation

1. Pose landmark indices 11 (left shoulder) and 12 (right shoulder) define the body frame.
2. `mid = (shoulder_left.xy + shoulder_right.xy) / 2`.
3. `width = ||shoulder_left.xy - shoulder_right.xy||`, floored at 1e-3, and 1.0 if not finite.
4. For pose and hands alike: `x = (x - mid.x) / width`, `y = (y - mid.y) / width`, `z = z / width`.
5. Visibility is passed through untouched.

Consequence: the model is invariant to where the signer stands in the frame and to camera
distance. It is not invariant to rotation; the camera is assumed roughly frontal.

## Hands

MediaPipe reports up to two hands with a handedness label. One hand is placed by its label
(left slot 0, right slot 1). Two hands are ordered by wrist x and assigned slots 0 and 1 in
that order. A missing hand is zero-filled, so absence and "hand at origin" are the same value.
Anything that needs to distinguish them must read the visibility channel of the pose or the
raw presence flags, which the extraction script records separately.

## Time

Clips are resampled to a fixed 8 frames by linear interpolation over the clip's own frame
index, so a 5-frame clip and a 30-frame clip both produce (8, 258). The ONNX graph declares the
time axis dynamic, but the API always sends 8.

## Changing this contract

Any change to layout, order or normalisation is a breaking change: retrain, bump the version
in `models/model_meta.json`, and update both implementations in the same commit.
