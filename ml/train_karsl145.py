"""Train and evaluate the Ishara isolated-sign classifier on the 145-sign KArSL set.

Reuses the repo's own model and feature handling:
  * SignGRU, resample_time, ClipDataset  -> ml/train.py
  * 258-dim features                     -> ml/extract_landmarks.py frame_features

Two protocols, both reported with top-1 and top-5:

  A. stratified random split by clip (same signer on both sides -> inflated)
  B. signer-independent: hold whole signers out. Primary fold is signer 03 held
     out (the repo's convention in docs/EVAL_SIGNER_INDEPENDENT.md). Folds holding
     out 01 and 02 run too, for the range.

Training is fixed-epoch with no validation-based selection, so the test set is
never used to pick a checkpoint. Multiple seeds are reported individually.

Usage:
  python3 ml/train_karsl145.py --pose-dir /downloads/karsl/pose --out-dir artifacts/karsl145
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train import SignGRU, resample_time  # noqa: E402


# ---------------------------------------------------------------- data loading
def load_clips(pose_dir):
    clips = []
    for path in sorted(glob.glob(os.path.join(pose_dir, "*.npz"))):
        with np.load(path, allow_pickle=False) as z:
            clips.append({
                "path": path,
                "sign_id": int(z["sign_id"]),
                "signer": str(z["signer"]),
                "recording_id": str(z["recording_id"]),
                "gloss": str(z["gloss"]),
                "karsl_id": int(z["karsl_id"]),
                "duration_s": float(z["duration_s"]),
                "n_frames_extracted": int(z["features"].shape[0]),
                "left_rate": float(np.mean(z["left"])) if "left" in z else float("nan"),
                "right_rate": float(np.mean(z["right"])) if "right" in z else float("nan"),
                "pose_rate": float(np.mean(z["present"])),
            })
    return clips


class ClipDS(Dataset):
    def __init__(self, items, label_index, n_frames):
        self.items = items
        self.label_index = label_index
        self.n_frames = n_frames

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        c = self.items[i]
        with np.load(c["path"], allow_pickle=False) as z:
            feats = z["features"].astype(np.float32)
        feats = resample_time(feats, self.n_frames)
        return torch.from_numpy(feats), torch.tensor(self.label_index[c["sign_id"]], dtype=torch.long)


# ---------------------------------------------------------------- train / eval
def train_one(train_items, n_classes, feat_dim, n_frames, epochs, seed, lr=3e-3, bs=64, hidden=128):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    label_index = {}
    for c in train_items:
        label_index.setdefault(c["sign_id"], len(label_index))
    ds = ClipDS(train_items, label_index, n_frames)
    dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=0, drop_last=False)

    model = SignGRU(n_classes=n_classes, feat_dim=feat_dim, hidden=hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot = corr = 0
        for x, y in dl:
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += len(y)
            corr += int((logits.argmax(1) == y).sum())
        sched.step()
    train_time = time.time() - t0
    return model, label_index, train_time


@torch.no_grad()
def predict(model, items, label_index, n_frames, bs=128):
    model.eval()
    idx2sign = {v: k for k, v in label_index.items()}
    rows = []
    for start in range(0, len(items), bs):
        chunk = items[start:start + bs]
        batch = []
        for c in chunk:
            with np.load(c["path"], allow_pickle=False) as z:
                batch.append(resample_time(z["features"].astype(np.float32), n_frames))
        x = torch.from_numpy(np.stack(batch))
        logits = model(x)
        k = min(5, logits.shape[1])
        probs = torch.softmax(logits, dim=1)
        top = logits.topk(k, dim=1).indices
        for i, c in enumerate(chunk):
            y = label_index[c["sign_id"]]
            rows.append({
                "karsl_id": c["karsl_id"],
                "gloss": c["gloss"],
                "signer": c["signer"],
                "duration_s": c["duration_s"],
                "true": c["sign_id"],
                "pred": int(idx2sign[int(top[i, 0])]),
                "top5": [int(idx2sign[int(t)]) for t in top[i]],
                "hit1": int(top[i, 0].item() == y),
                "hit5": int((top[i] == y).any().item()),
                "probs": probs[i].numpy().astype(np.float32),
                "label_index": label_index,
            })
    return rows


def summarize(rows):
    n = max(len(rows), 1)
    per_class = collections.defaultdict(lambda: {"n": 0, "top1": 0, "top5": 0, "gloss": "", "karsl_id": -1})
    for r in rows:
        p = per_class[r["true"]]
        p["n"] += 1
        p["top1"] += r["hit1"]
        p["top5"] += r["hit5"]
        p["gloss"] = r["gloss"]
        p["karsl_id"] = r["karsl_id"]
    fast = [r for r in rows if r["duration_s"] < 2.0]
    slow = [r for r in rows if r["duration_s"] >= 2.0]
    return {
        "n_test": len(rows),
        "top1": round(sum(r["hit1"] for r in rows) / n, 4),
        "top5": round(sum(r["hit5"] for r in rows) / n, 4),
        "n_classes_tested": len(per_class),
        "classes_with_zero_top1": sum(1 for v in per_class.values() if v["top1"] == 0),
        "under_2s": {"n": len(fast),
                     "top1": round(sum(r["hit1"] for r in fast) / max(len(fast), 1), 4),
                     "top5": round(sum(r["hit5"] for r in fast) / max(len(fast), 1), 4)},
        "over_2s": {"n": len(slow),
                    "top1": round(sum(r["hit1"] for r in slow) / max(len(slow), 1), 4),
                    "top5": round(sum(r["hit5"] for r in slow) / max(len(slow), 1), 4)},
        "worst_classes": sorted(
            ({"sign_id": int(k), "karsl_id": v["karsl_id"], "gloss": v["gloss"], "n": v["n"],
              "top1": round(v["top1"] / v["n"], 3), "top5": round(v["top5"] / v["n"], 3)}
             for k, v in per_class.items()),
            key=lambda r: (r["top1"], -r["n"]))[:15],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-dir", required=True)
    ap.add_argument("--out-dir", default="artifacts/karsl145")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--fold-seeds", type=int, default=1, help="seeds for the extra signer folds")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--quick", action="store_true", help="1 seed, few epochs, for timing")
    ap.add_argument("--protocols", default="AB", help="which protocols to run, e.g. A or B")
    ap.add_argument("--signers", default="01,02,03", help="signers to hold out in protocol B")
    args = ap.parse_args()
    if args.quick:
        args.seeds = 1
        args.fold_seeds = 1
        args.epochs = min(args.epochs, 5)

    os.makedirs(args.out_dir, exist_ok=True)
    clips = load_clips(args.pose_dir)
    print(f"{len(clips)} clips, {len({c['sign_id'] for c in clips})} classes, "
          f"signers {sorted({c['signer'] for c in clips})}", flush=True)
    feat_dim = 258
    with np.load(clips[0]["path"], allow_pickle=False) as z:
        feat_dim = int(z["features"].shape[1])

    by_class = collections.defaultdict(list)
    for c in clips:
        by_class[c["sign_id"]].append(c)

    results = {"feat_dim": feat_dim, "n_frames": args.frames, "epochs": args.epochs,
               "n_clips": len(clips), "n_classes": len(by_class),
               "signers": sorted({c["signer"] for c in clips}),
               "extractor": "ml/extract_landmarks.py frame_features (pose 132 + left 63 + right 63), "
                            "via ml/extract_karsl145.py; frames read by extract_video_landmarks.read_frames",
               "protocols": {}}

    # ---- protocol A: stratified random split by clip
    A = {"runs": []}
    if "A" in args.protocols:
        print("\n=== A: stratified random split ===", flush=True)
        for s in range(args.seeds):
            rng = random.Random(1000 + s)
            train, test = [], []
            for sid, rows in by_class.items():
                rows = list(rows)
                rng.shuffle(rows)
                k = max(1, int(round(len(rows) * args.test_frac)))
                test.extend(rows[:k])
                train.extend(rows[k:])
            t0 = time.time()
            model, li, tt = train_one(train, len({c["sign_id"] for c in train}), feat_dim,
                                      args.frames, args.epochs, seed=s)
            rows = predict(model, test, li, args.frames)
            summ = summarize(rows)
            summ.update({"seed": s, "n_train": len(train), "n_test_clips": len(test),
                         "train_seconds": round(tt, 1), "wall_seconds": round(time.time() - t0, 1),
                         "train_signers": sorted({c["signer"] for c in train}),
                         "test_signers": sorted({c["signer"] for c in test})})
            A["runs"].append(summ)
            print(json.dumps({k: v for k, v in summ.items() if k != "worst_classes"}), flush=True)
            torch.save({"state_dict": model.state_dict(), "label_index": li, "feat_dim": feat_dim},
                       os.path.join(args.out_dir, f"A_random_seed{s}.pt"))
        A["top1_mean"] = round(float(np.mean([r["top1"] for r in A["runs"]])), 4)
        A["top1_sd"] = round(float(np.std([r["top1"] for r in A["runs"]])), 4)
        A["top5_mean"] = round(float(np.mean([r["top5"] for r in A["runs"]])), 4)
        A["top5_sd"] = round(float(np.std([r["top5"] for r in A["runs"]])), 4)
        results["protocols"]["A_random"] = A

    # ---- protocol B: signer-independent, leave one signer out
    B = {"folds": {}}
    if "B" in args.protocols:
        print("\n=== B: signer-independent ===", flush=True)
        wanted = [x.strip() for x in args.signers.split(",") if x.strip()]
    for signer in [x for x in sorted({c["signer"] for c in clips}) if x in wanted]:
            n_seeds = args.seeds if signer == "03" else args.fold_seeds
            fold = {"held_out_signer": signer, "runs": []}
            train = [c for c in clips if c["signer"] != signer]
            train_classes = {c["sign_id"] for c in train}
            test_all = [c for c in clips if c["signer"] == signer]
            test = [c for c in test_all if c["sign_id"] in train_classes]
            fold.update({"n_train_clips": len(train), "n_train_classes": len(train_classes),
                         "n_train_signers": sorted({c["signer"] for c in train}),
                         "n_test_clips_available": len(test_all), "n_test_clips_scored": len(test),
                         "n_test_classes": len({c["sign_id"] for c in test}),
                         "n_test_clips_unscorable": len(test_all) - len(test)})
            for s in range(n_seeds):
                t0 = time.time()
                model, li, tt = train_one(train, len(train_classes), feat_dim,
                                          args.frames, args.epochs, seed=s)
                rows = predict(model, test, li, args.frames)
                summ = summarize(rows)
                summ.update({"seed": s, "train_seconds": round(tt, 1),
                             "wall_seconds": round(time.time() - t0, 1)})
                fold["runs"].append(summ)
                print(json.dumps({k: v for k, v in summ.items() if k != "worst_classes"}), flush=True)
                torch.save({"state_dict": model.state_dict(), "label_index": li,
                            "feat_dim": feat_dim, "held_out_signer": signer},
                           os.path.join(args.out_dir, f"B_signer{signer}_seed{s}.pt"))
            fold["top1_mean"] = round(float(np.mean([r["top1"] for r in fold["runs"]])), 4)
            fold["top5_mean"] = round(float(np.mean([r["top5"] for r in fold["runs"]])), 4)
            if len(fold["runs"]) > 1:
                fold["top1_sd"] = round(float(np.std([r["top1"] for r in fold["runs"]])), 4)
                fold["top5_sd"] = round(float(np.std([r["top5"] for r in fold["runs"]])), 4)
            B["folds"][signer] = fold
    results["protocols"]["B_signer_independent"] = B

    # ---- feature quality
    results["features"] = {
        "mean_pose_rate": round(float(np.mean([c["pose_rate"] for c in clips])), 4),
        "mean_left_rate": round(float(np.mean([c["left_rate"] for c in clips])), 4),
        "mean_right_rate": round(float(np.mean([c["right_rate"] for c in clips])), 4),
        "clips_with_no_hand": sum(1 for c in clips if c["left_rate"] == 0 and c["right_rate"] == 0),
        "clips_with_one_hand_only": sum(1 for c in clips
                                        if (c["left_rate"] > 0) != (c["right_rate"] > 0)),
    }
    results["durations"] = {
        "under_2s": sum(1 for c in clips if c["duration_s"] < 2.0),
        "median_s": round(float(np.median([c["duration_s"] for c in clips])), 3),
        "min_s": round(float(min(c["duration_s"] for c in clips)), 3),
        "max_s": round(float(max(c["duration_s"] for c in clips)), 3),
    }
    with open(os.path.join(args.out_dir, "karsl145_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print("\nwrote", os.path.join(args.out_dir, "karsl145_metrics.json"), flush=True)
    headline = {"A_top1": A.get("top1_mean"), "A_top5": A.get("top5_mean")}
    if "03" in B.get("folds", {}):
        headline["B03_top1"] = B["folds"]["03"]["top1_mean"]
        headline["B03_top5"] = B["folds"]["03"]["top5_mean"]
    print(json.dumps(headline), flush=True)


if __name__ == "__main__":
    main()
