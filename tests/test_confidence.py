"""The confidence gate: a clip the model cannot read must come back as "not sure".

A confident wrong sign is worse than no answer for a deaf user, so the recogniser reports a
confidence and an abstain flag, and the app is expected to ask for a repeat when abstain is true.
This test pins the contract: the fields exist, confidence is a probability, and landmarks with no
pose at all do not produce a confident answer.

Needs numpy and onnxruntime, like the model smoke test.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "services", "api"))

from inference import SignRecognizer  # noqa: E402


def main():
    rec = SignRecognizer()
    zeros = np.zeros((8, 258), dtype=np.float32)
    out = rec.recognize(zeros, top_k=3)

    for key in ("top", "confidence", "margin", "abstain", "abstain_threshold"):
        assert key in out, f"missing {key} in {sorted(out)}"
    assert 0.0 <= out["confidence"] <= 1.0, out["confidence"]
    assert 0.0 <= out["margin"] <= 1.0, out["margin"]
    assert isinstance(out["abstain"], bool), type(out["abstain"])
    assert out["abstain"] is True, f"empty landmarks should abstain, got confidence {out['confidence']}"
    assert len(out["top"]) == 3, out["top"]

    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.2, size=(8, 258)).astype(np.float32)
    out2 = rec.recognize(noise, top_k=5)
    assert out2["confidence"] >= 0.0
    assert out2["abstain"] in (True, False)

    # an explicit threshold wins over the model default, so a deployment can tighten the gate
    strict = rec.recognize(noise, top_k=3, abstain_threshold=1.01)
    assert strict["abstain"] is True, strict
    assert strict["abstain_threshold"] == 1.01, strict["abstain_threshold"]

    print(f"ok: confidence {out['confidence']} abstains on empty landmarks, "
          f"threshold {out['abstain_threshold']}, top {out['top'][0]}")


if __name__ == "__main__":
    main()
