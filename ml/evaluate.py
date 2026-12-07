"""Evaluate the trained SignBridge classifier on a held-out set of clips.

The point of this script is the signer-independent number: train on the clips of the
signers you have, evaluate on the clips of a signer the model has never seen. It also
reports class coverage, because a held-out test shard does not necessarily contain
every sign, and a top-1 on 300 of 502 classes is not the same claim as on all 502.

Usage:
  python3 ml/evaluate.py --weights artifacts/sign_gru.pt --test-dir /downloads/karsl/test_s3 \
      --out artifacts/eval_signer_independent.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os

import numpy as np
import torch

from train import SignGRU, load_items, resample_time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="sign_gru.pt written by train.py")
    ap.add_argument("--test-dir", required=True, help="directory of held-out .npz clips")
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--n-frames", type=int, default=8)
    args = ap.parse_args()

    ckpt = torch.load(args.weights, map_location="cpu")
    sign_ids = ckpt["sign_ids"]
    label_index = {sid: i for i, sid in enumerate(sign_ids)}

    model = SignGRU(n_classes=len(sign_ids), feat_dim=ckpt.get("feat_dim", 258))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    items = load_items(args.test_dir)
    if not items:
        raise SystemExit(f"no clips in {args.test_dir}")

    # clips whose sign never appeared in training cannot be scored against this head
    unseen = sorted({sid for _, sid, _, _ in items if sid not in label_index})
    scored = [(p, sid) for p, sid, _, _ in items if sid in label_index]

    top1 = top5 = 0
    per_class = collections.defaultdict(lambda: {"n": 0, "top1": 0, "top5": 0})
    confusions = collections.Counter()

    with torch.no_grad():
        for start in range(0, len(scored), args.batch_size):
            chunk = scored[start:start + args.batch_size]
            batch = []
            for path, _ in chunk:
                with np.load(path, allow_pickle=False) as z:
                    batch.append(resample_time(z["features"].astype(np.float32), args.n_frames))
            x = torch.from_numpy(np.stack(batch))
            logits = model(x)
            k = min(5, logits.shape[1])
            top = logits.topk(k, dim=1).indices
            for i, (_, sid) in enumerate(chunk):
                y = label_index[sid]
                hit1 = int(top[i, 0].item() == y)
                hit5 = int((top[i] == y).any().item())
                top1 += hit1
                top5 += hit5
                rec = per_class[sid]
                rec["n"] += 1
                rec["top1"] += hit1
                rec["top5"] += hit5
                if not hit1:
                    pred = sign_ids[top[i, 0].item()]
                    confusions[(sid, pred)] += 1

    n = max(len(scored), 1)
    signers = sorted({s for *_, s in items})
    result = {
        "weights": args.weights,
        "test_dir": args.test_dir,
        "test_signers": signers,
        "n_clips": len(items),
        "n_scored": len(scored),
        "n_classes_trained": len(sign_ids),
        "n_classes_in_test": len(per_class),
        "n_classes_unseen_in_train": len(unseen),
        "top1": round(top1 / n, 4),
        "top5": round(top5 / n, 4),
        "mean_clips_per_test_class": round(len(scored) / max(len(per_class), 1), 1),
        "per_class": {str(k): v for k, v in sorted(per_class.items())},
        "worst_classes": sorted(
            ({"sign_id": k, **v, "top1_rate": round(v["top1"] / v["n"], 3)} for k, v in per_class.items()),
            key=lambda r: (r["top1_rate"], -r["n"]))[:15],
        "top_confusions": [
            {"true_sign_id": a, "predicted_sign_id": b, "count": c}
            for (a, b), c in confusions.most_common(15)
        ],
    }
    print(json.dumps({k: v for k, v in result.items() if k not in ("per_class", "worst_classes")}, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
