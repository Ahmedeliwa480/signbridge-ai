"""Inference-time augmentation and ensembling, measured on a held-out signer.

The shipped model sees one 8-frame window per sign. A sign performed slightly slower or faster
than the training average lands between frames, so averaging the prediction over a few nearby
windows is a free accuracy check that costs no new data and no retraining.

This script reports, on the same held-out clips:
  base     one window, one model
  tta      one model, averaged over 5 nearby windows
  ens      several models, one window each
  ens+tta  several models, averaged over the same windows

Selection never touches the held-out clips: the models come from the training-signer validation
split chosen earlier, and each configuration is scored once.

Usage:
  python3 ml/tta_eval.py --test /downloads/karsl/c_test_v2 \
      --weights artifacts/exp_core145/base_hard_s1.pt artifacts/exp_core145/base_hard_s2.pt \
      --out artifacts/tta_h02.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_aug import N_FRAMES, SignNet, load_dir, resample_time  # noqa: E402


def window(feats, offset):
    """Resample a clip to N_FRAMES after trimming or padding by `offset` frames of span."""
    t = feats.shape[0]
    if offset == 0 or t < 3:
        return resample_time(feats, N_FRAMES)
    span = t + offset
    lo = max(0, (t - span) // 2)
    hi = min(t, lo + span)
    if hi - lo < 2:
        return resample_time(feats, N_FRAMES)
    return resample_time(feats[lo:hi], N_FRAMES)


def probs_for(models, clips, idxs, offsets):
    out = np.zeros((len(idxs), models[0][1]), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(idxs), 64):
            chunk = idxs[start:start + 64]
            acc = np.zeros((len(chunk), models[0][1]), dtype=np.float32)
            for model, n_classes in models:
                for off in offsets:
                    x = torch.from_numpy(np.stack([window(clips[i]["feats"], off) for i in chunk]))
                    acc += torch.softmax(model(x), dim=1).numpy()
            out[start:start + len(chunk)] = acc / (len(models) * len(offsets))
    return out


def metrics(p, y):
    pred = p.argmax(1)
    top5 = np.argsort(-p, axis=1)[:, :5]
    return round(float((pred == y).mean()), 4), round(float((top5 == y[:, None]).any(1).mean()), 4)


def load_model(path):
    ckpt = torch.load(path, map_location="cpu")
    sd = ckpt["state_dict"]
    # Read the architecture off the weights, so an ensemble can mix configs
    # (128 and 192 hidden, attention or mean pooling) instead of only seeds.
    hidden = sd["gru.weight_ih_l0"].shape[0] // 3
    layers = 2 if any(k.startswith("gru.weight_ih_l1") for k in sd) else 1
    pooling = "attn" if any(k.startswith("att.") for k in sd) else "mean"
    model = SignNet(ckpt["feat_dim"], len(ckpt["sign_ids"]), hidden=hidden, layers=layers,
                    dropout=0.0, pooling=pooling)
    model.load_state_dict(sd)
    model.eval()
    return model, len(ckpt["sign_ids"]), ckpt["sign_ids"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    loaded = [load_model(w) for w in args.weights]
    sign_ids = loaded[0][2]
    label_of = {sid: i for i, sid in enumerate(sign_ids)}
    clips = [c for c in load_dir(args.test) if c["sign_id"] in label_of]
    idxs = list(range(len(clips)))
    y = np.array([label_of[c["sign_id"]] for c in clips])

    single = [(loaded[0][0], loaded[0][1])]
    allm = [(m, n) for m, n, _ in loaded]
    offsets_tta = [-2, -1, 0, 1, 2]
    result = {
        "test_dir": args.test,
        "weights": args.weights,
        "n_clips": len(clips),
        "n_classes": len(sign_ids),
        "test_signers": sorted({c["signer"] for c in clips}),
    }
    for name, models, offsets in (
        ("base", single, [0]),
        ("tta", single, offsets_tta),
        ("ens", allm, [0]),
        ("ens_tta", allm, offsets_tta),
    ):
        p = probs_for(models, clips, idxs, offsets)
        t1, t5 = metrics(p, y)
        result[name] = {"top1": t1, "top5": t5}
        print(json.dumps({"config": name, "top1": t1, "top5": t5}), flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
