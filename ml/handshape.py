"""Handshape features on top of the 258-dim landmark vector.

Why this exists: the digits (KArSL signs 1 to 5, which are 0 to 4) are static signs with about
six times less motion than the rest of the vocabulary, and the GRU classifier fails them on a
signer it has never seen. The stored 258 numbers already contain every hand landmark, so the
finger geometry can be derived without touching the video again.

Layout added per hand, 21 landmarks per hand in the MediaPipe order:

  15 joint angles: 5 fingers x (MCP, PIP, DIP), in radians
   4 tip-to-wrist distances, normalised by palm length
   3 palm orientation terms: palm normal, and the wrist-to-middle-MCP direction

Hands are the same slots as the base features (left 0, right 1). A missing hand is all zeros
with its validity flag at 0, so absence is never confused with a straight hand.
"""
from __future__ import annotations

import numpy as np

FINGERS = {
    "thumb": [0, 1, 2, 3, 4],
    "index": [0, 5, 6, 7, 8],
    "middle": [0, 9, 10, 11, 12],
    "ring": [0, 13, 14, 15, 16],
    "pinky": [0, 17, 18, 19, 20],
}
TIPS = [4, 8, 12, 16, 20]
PER_HAND = 15 + 4 + 3  # angles, tip distances, orientation
HANDSHAPE_DIM = PER_HAND * 2 + 2  # + one validity flag per hand


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1, v2 = a - b, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    cos = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.arccos(cos))


def hand_features(pts: np.ndarray, present: bool) -> np.ndarray:
    """21x3 hand landmarks in, PER_HAND features plus a validity flag out."""
    out = np.zeros(PER_HAND + 1, dtype=np.float32)
    if not present:
        return out
    wrist = pts[0]
    palm = np.linalg.norm(pts[9] - wrist)
    if not np.isfinite(palm) or palm < 1e-6:
        palm = 1.0
    i = 0
    for chain in FINGERS.values():
        for j in (1, 2, 3):
            out[i] = _angle(pts[chain[j - 1]], pts[chain[j]], pts[chain[j + 1]])
            i += 1
    for tip in TIPS:
        out[i] = float(np.linalg.norm(pts[tip] - wrist) / palm)
        i += 1
    normal = np.cross(pts[5] - wrist, pts[17] - wrist)
    norm = np.linalg.norm(normal)
    out[i:i + 3] = (normal / norm) if norm > 1e-8 else np.zeros(3, dtype=np.float32)
    out[PER_HAND] = 1.0
    return out


def handshape_from_features(frames: np.ndarray) -> np.ndarray:
    """(T, 258) base features in, (T, HANDSHAPE_DIM) handshape features out."""
    frames = np.asarray(frames, dtype=np.float32)
    if frames.ndim == 1:
        frames = frames[None, :]
    out = np.zeros((frames.shape[0], HANDSHAPE_DIM), dtype=np.float32)
    for t, row in enumerate(frames):
        left = row[132:195].reshape(21, 3)
        right = row[195:258].reshape(21, 3)
        lf = hand_features(left, bool(np.abs(left).sum() > 0))
        rf = hand_features(right, bool(np.abs(right).sum() > 0))
        out[t, :PER_HAND + 1] = lf
        out[t, PER_HAND + 1:] = rf
    return out


def augment(frames: np.ndarray) -> np.ndarray:
    """Base features with the handshape block appended, ready for training."""
    base = np.asarray(frames, dtype=np.float32)
    if base.ndim == 1:
        base = base[None, :]
    return np.concatenate([base, handshape_from_features(base)], axis=1)
