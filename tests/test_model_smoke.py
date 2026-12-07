"""Smoke test: the committed ONNX model loads and returns a sane distribution.

Needs only numpy and onnxruntime, so CI runs without torch, mediapipe or the dataset.
"""
import json
import os

import numpy as np
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models", "sign_gru.onnx")
META = os.path.join(ROOT, "models", "model_meta.json")


def main():
    with open(META, encoding="utf-8") as fh:
        meta = json.load(fh)
    sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    feat_dim = int(meta.get("feat_dim", 258))
    x = np.zeros((1, 8, feat_dim), dtype=np.float32)
    logits = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    assert logits.shape == (1, len(meta["sign_ids"])), logits.shape
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    assert abs(float(probs.sum()) - 1.0) < 1e-5
    print(f"ok: {len(meta['sign_ids'])} classes, logits {logits.shape}")


if __name__ == "__main__":
    main()
