"""A metric classifier with no gradient descent, as a check on the GRU.

The GRU memorises the signers it trains on: 99 to 100 percent on their own recordings, 40 to 50 on
someone new. A nearest-centroid classifier cannot memorise people the same way, because it only
ever compares a clip to a class average. With two training signers that can be an advantage, and it
takes seconds instead of minutes, so it is worth knowing whether the learned model is actually
earning its complexity.

Features per clip: the time-average and the standard deviation over time of every column, which
keeps handshape geometry, hand position and the amount of movement, and drops the exact frame
order. Distance is Euclidean after standardising each column with the training set's statistics.
A per-signer variant standardises within the clip's own signer, using that signer's statistics.

Usage:
  python3 ml/prototype.py --train /downloads/karsl/c_train_v2 --test /downloads/karsl/c_test_v2 \
      --calib /downloads/karsl/v2_calib --out artifacts/prototype_h02.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_aug import load_dir  # noqa: E402


def pool(clip):
    f = clip["feats"]
    return np.concatenate([f.mean(0), f.std(0)]).astype(np.float32)


def standardise(X, mu, sd):
    return (X - mu) / np.where(sd < 1e-6, 1.0, sd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--signer-norm", action="store_true",
                    help="standardise each clip with its own signer's statistics")
    args = ap.parse_args()

    train = load_dir(args.train)
    test = load_dir(args.test)
    label_of = {sid: i for i, sid in enumerate(sorted({c["sign_id"] for c in train}))}
    test = [c for c in test if c["sign_id"] in label_of]

    Xtr = np.stack([pool(c) for c in train])
    ytr = np.array([label_of[c["sign_id"]] for c in train])
    Xte = np.stack([pool(c) for c in test])
    yte = np.array([label_of[c["sign_id"]] for c in test])

    if args.signer_norm:
        def per_signer_standardise(X, groups):
            out = X.copy()
            for g in set(groups):
                m = np.array([s == g for s in groups])
                if m.sum() < 2:
                    continue
                out[m] = standardise(X[m], X[m].mean(0), X[m].std(0))
            return out

        Xtr = per_signer_standardise(Xtr, [c["signer"] for c in train])
        Xte = per_signer_standardise(Xte, [c["signer"] for c in test])
    else:
        mu, sd = Xtr.mean(0), Xtr.std(0)
        Xtr, Xte = standardise(Xtr, mu, sd), standardise(Xte, mu, sd)

    classes = np.unique(ytr)
    C = np.stack([Xtr[ytr == c].mean(0) for c in classes])
    d = ((Xte[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    pred = classes[d.argmin(1)]
    top1 = float((pred == yte).mean())
    k = min(5, len(classes))
    top5 = float(np.mean([yte[i] in classes[np.argsort(d[i])[:k]] for i in range(len(yte))]))

    result = {
        "train_dir": args.train, "test_dir": args.test,
        "n_train": len(train), "n_test": len(test), "n_classes": len(classes),
        "train_signers": sorted({c["signer"] for c in train}),
        "test_signers": sorted({c["signer"] for c in test}),
        "signer_norm": args.signer_norm,
        "top1": round(top1, 4), "top5": round(top5, 4),
    }
    print(json.dumps(result, indent=2))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
