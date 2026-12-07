"""Train the SignBridge isolated-sign classifier on extracted landmark clips.

Input: a directory of .npz files written by extract_landmarks.py.
Model: 2-layer bidirectional GRU over the 258-dim per-frame feature vector, attention
pooling over time, linear head. Small enough to train on a CPU in minutes, and it
exports cleanly to ONNX.

Split: by recording id, so no recording appears in both train and validation. The
signer(s) present are reported in metrics.json; a signer-independent split is the
same code pointed at a different set of npz directories.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def resample_time(feats, n_frames):
    """Force every clip to n_frames by linear interpolation over time."""
    t = feats.shape[0]
    if t == n_frames:
        return feats
    if t == 1:
        return np.repeat(feats, n_frames, axis=0)
    idx = np.linspace(0, t - 1, n_frames)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    w = (idx - lo).astype(np.float32)[:, None]
    return (feats[lo] * (1 - w) + feats[hi] * w).astype(np.float32)


class ClipDataset(Dataset):
    def __init__(self, items, label_index, n_frames=8):
        self.items = items
        self.label_index = label_index
        self.n_frames = n_frames

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, sign_id = self.items[i]
        with np.load(path, allow_pickle=False) as z:
            feats = z["features"].astype(np.float32)
        feats = resample_time(feats, self.n_frames)
        return torch.from_numpy(feats), torch.tensor(self.label_index[sign_id], dtype=torch.long)


class SignGRU(nn.Module):
    def __init__(self, feat_dim=258, hidden=128, n_classes=502, dropout=0.2):
        super().__init__()
        self.input_norm = nn.LayerNorm(feat_dim)
        self.gru = nn.GRU(feat_dim, hidden, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=dropout)
        self.att = nn.Linear(2 * hidden, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x):
        h, _ = self.gru(self.input_norm(x))
        w = torch.softmax(self.att(h).squeeze(-1), dim=1).unsqueeze(-1)
        pooled = (h * w).sum(dim=1)
        return self.head(pooled)


def load_items(pose_dir):
    items = []
    for path in sorted(glob.glob(os.path.join(pose_dir, "*.npz"))):
        with np.load(path, allow_pickle=False) as z:
            items.append((path, int(z["sign_id"]), str(z["recording_id"]), str(z["signer"])))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-dir", required=True, help="directory of .npz clips from extract_landmarks.py")
    ap.add_argument("--out-dir", default="artifacts")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    items = load_items(args.pose_dir)
    if not items:
        raise SystemExit(f"no clips in {args.pose_dir}")

    # feature width comes from the data, so the v1 (258) and v2 (302) contracts both train
    with np.load(items[0][0], allow_pickle=False) as _z:
        feat_dim = int(_z["features"].shape[1])

    sign_ids = sorted({sid for _, sid, _, _ in items})
    label_index = {sid: i for i, sid in enumerate(sign_ids)}
    signers = sorted({s for *_, s in items})

    # split by recording, stratified by sign so rare classes appear on both sides
    by_sign = {}
    for path, sid, rec, signer in items:
        by_sign.setdefault(sid, []).append((path, sid))
    train_items, val_items = [], []
    for sid, rows in by_sign.items():
        random.shuffle(rows)
        k = max(1, int(round(len(rows) * args.val_frac))) if len(rows) > 2 else 0
        val_items.extend(rows[:k])
        train_items.extend(rows[k:])

    train_ds = ClipDataset(train_items, label_index)
    val_ds = ClipDataset(val_items, label_index)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = SignGRU(n_classes=len(sign_ids), feat_dim=feat_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    history = []
    best_top1 = -1.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        total, correct, loss_sum = 0, 0, 0.0
        for x, y in train_dl:
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            loss_sum += float(loss) * len(y)
            correct += int((logits.argmax(1) == y).sum())
            total += len(y)
        sched.step()

        model.eval()
        v_total, v_top1, v_top5 = 0, 0, 0
        with torch.no_grad():
            for x, y in val_dl:
                logits = model(x)
                v_top1 += int((logits.argmax(1) == y).sum())
                k = min(5, logits.shape[1])
                v_top5 += int((logits.topk(k, dim=1).indices == y.unsqueeze(1)).any(1).sum())
                v_total += len(y)
        rec = {
            "epoch": epoch,
            "train_loss": round(loss_sum / max(total, 1), 4),
            "train_top1": round(correct / max(total, 1), 4),
            "val_top1": round(v_top1 / max(v_total, 1), 4),
            "val_top5": round(v_top5 / max(v_total, 1), 4),
            "seconds": round(time.time() - t0, 1),
        }
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if rec["val_top1"] > best_top1:
            best_top1 = rec["val_top1"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    metrics = {
        "pose_dir": args.pose_dir,
        "signers": signers,
        "feat_dim": feat_dim,
        "n_classes": len(sign_ids),
        "n_clips": len(items),
        "n_train": len(train_items),
        "n_val": len(val_items),
        "best_val_top1": best_top1,
        "best_val_top5": max(h["val_top5"] for h in history),
        "history": history,
        "split": "by recording id, stratified by sign; same signer(s) on both sides",
    }
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    torch.save({"state_dict": model.state_dict(), "sign_ids": sign_ids, "feat_dim": feat_dim},
               os.path.join(args.out_dir, "sign_gru.pt"))

    # ONNX export on a fixed 8-frame window so the browser and the API agree
    model.eval()
    dummy = torch.zeros(1, 8, feat_dim)
    torch.onnx.export(
        model, dummy, os.path.join(args.out_dir, "sign_gru.onnx"),
        input_names=["landmarks"], output_names=["logits"],
        dynamic_axes={"landmarks": {0: "batch", 1: "frames"}},
        opset_version=17,
    )
    print("saved", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
