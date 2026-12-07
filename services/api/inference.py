"""Inference for the SignBridge isolated-sign model.

Loads the exported ONNX model plus the KArSL-502 label list and turns a landmark
sequence into ranked Arabic glosses.
"""
from __future__ import annotations

import json
import os
from typing import Iterable

import numpy as np

FEAT_DIM = 258
DEFAULT_FRAMES = 8
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("SIGNBRIDGE_MODEL_DIR", os.path.join(HERE, "..", "..", "models"))


def resample_time(feats: np.ndarray, n_frames: int = DEFAULT_FRAMES) -> np.ndarray:
    t = feats.shape[0]
    if t == n_frames:
        return feats.astype(np.float32)
    if t == 1:
        return np.repeat(feats, n_frames, axis=0).astype(np.float32)
    idx = np.linspace(0, t - 1, n_frames)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    w = (idx - lo).astype(np.float32)[:, None]
    return (feats[lo] * (1 - w) + feats[hi] * w).astype(np.float32)


class SignRecognizer:
    def __init__(self, model_path: str | None = None, labels_path: str | None = None):
        import onnxruntime as ort

        self.model_path = model_path or os.path.join(MODEL_DIR, "sign_gru.onnx")
        self.session = ort.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

        labels_path = labels_path or os.path.join(MODEL_DIR, "karsl502_labels.json")
        with open(labels_path, "r", encoding="utf-8") as fh:
            labels = json.load(fh)
        self.ar = labels.get("AR_WORDS", [])
        self.en = labels.get("EN_WORDS", [])

        meta_path = os.path.join(MODEL_DIR, "model_meta.json")
        self.meta = {}
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as fh:
                self.meta = json.load(fh)
        # sign_id (1-based KArSL id) -> model output column
        self.sign_ids = self.meta.get("sign_ids") or list(range(1, len(self.ar) + 1))

    def _label(self, column: int) -> dict:
        sign_id = self.sign_ids[column] if column < len(self.sign_ids) else column + 1
        ar = self.ar[sign_id - 1] if 0 <= sign_id - 1 < len(self.ar) else None
        en = self.en[sign_id - 1] if 0 <= sign_id - 1 < len(self.en) else None
        return {"sign_id": sign_id, "arabic": ar, "english": en}

    def recognize(self, frames: Iterable[Iterable[float]], top_k: int = 5) -> dict:
        feats = np.asarray(frames, dtype=np.float32)
        if feats.ndim != 2 or feats.shape[1] != FEAT_DIM:
            raise ValueError(f"expected (T, {FEAT_DIM}) landmarks, got {feats.shape}")
        x = resample_time(feats)[None, ...]
        logits = self.session.run(None, {self.input_name: x})[0][0]
        logits = logits - logits.max()
        probs = np.exp(logits) / np.exp(logits).sum()
        order = np.argsort(-probs)[:top_k]
        return {
            "top": [dict(self._label(int(i)), confidence=round(float(probs[i]), 4)) for i in order],
            "frames_used": int(feats.shape[0]),
            "model": os.path.basename(self.model_path),
        }
