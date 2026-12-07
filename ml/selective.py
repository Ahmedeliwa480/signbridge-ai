"""Selective prediction: how accurate the answers are when the app may say "not sure".

Raw top-1 on a signer the model has never seen is about 44 percent on the 145-sign core
vocabulary. For a deaf user, a confident wrong answer is worse than no answer, and the product
can ask for a repeat. That turns accuracy into a trade: answer only the clips the model is sure
about, and the accuracy of the answers it does give rises.

This script measures that trade on the held-out signers, using the saved five-seed models.

  coverage   fraction of clips the app would answer (highest confidence first)
  precision  accuracy on the clips it answers

Usage:
  python3 ml/selective.py --test /downloads/karsl/c_test_v2 \
      --weights artifacts/exp_noise02/base_hard_s1.pt ... --out artifacts/selective_h02.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_aug import N_FRAMES, SignNet, load_dir, resample_time  # noqa: E402


def load_model(path):
    ckpt = torch.load(path, map_location="cpu")
    model = SignNet(ckpt["feat_dim"], len(ckpt["sign_ids"]), hidden=128, layers=2,
                    dropout=0.2, pooling="attn")
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["sign_ids"]


def probs_for(models, clips, n_classes):
    out = np.zeros((len(clips), n_classes), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(clips), 64):
            chunk = clips[start:start + 64]
            x = torch.from_numpy(np.stack([resample_time(c["feats"], N_FRAMES) for c in chunk]))
            acc = np.zeros((len(chunk), n_classes), dtype=np.float32)
            for m in models:
                acc += torch.softmax(m(x), dim=1).numpy()
            out[start:start + len(chunk)] = acc / len(models)
    return out


def curve(conf, correct, steps=19):
    order = np.argsort(-conf)
    c_sorted, y_sorted = correct[order], correct[order]
    rows = []
    n = len(c_sorted)
    for k in range(1, steps + 1):
        cov = k / steps
        take = max(1, int(round(cov * n)))
        rows.append({"coverage": round(take / n, 3),
                     "precision": round(float(y_sorted[:take].mean()), 4),
                     "threshold": round(float(c_sorted[take - 1]), 4)})
    return rows


def coverage_at(rows, target):
    ok = [r for r in rows if r["precision"] >= target]
    return max((r["coverage"] for r in ok), default=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    models, sign_ids = [], None
    for w in args.weights:
        m, ids = load_model(w)
        if sign_ids is None:
            sign_ids = ids
        models.append(m)
    label_of = {sid: i for i, sid in enumerate(sign_ids)}

    clips = [c for c in load_dir(args.test) if c["sign_id"] in label_of]
    p = probs_for(models, clips, len(sign_ids))
    y = np.array([label_of[c["sign_id"]] for c in clips])
    conf = p.max(1)
    correct = (p.argmax(1) == y).astype(np.float32)

    rows = curve(conf, correct)
    result = {
        "test_dir": args.test,
        "weights": args.weights,
        "n_clips": len(clips),
        "n_classes": len(sign_ids),
        "test_signers": sorted({c["signer"] for c in clips}),
        "raw_top1": round(float(correct.mean()), 4),
        "coverage_for_precision": {str(t): coverage_at(rows, t / 100) for t in (70, 75, 80, 85, 90, 95)},
        "curve": rows,
    }
    print(json.dumps({k: v for k, v in result.items() if k != "curve"}, indent=2), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
