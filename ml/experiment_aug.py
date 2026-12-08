"""Held-out-signer experiments: does augmentation or a bigger temporal model close the gap?

The measured problem: the same model scores 47.7 percent top-1 on the 145-sign core vocabulary
when the test signer was never seen in training, and 98 percent on clips from a signer it trained
on. The difference is not the vocabulary and not the feature set; it is that the model has seen
two people and expects a third to look like them. The cheap levers against that are augmentation
(make two signers look like many) and model capacity/ensembling.

Rules this script holds itself to:
  - the test signer is never used for any choice. Model selection uses a validation split carved
    out of the *training* signers' recordings, stratified by sign.
  - the test number is reported once per configuration, at the epoch the validation split chose.
  - every configuration prints the same fields so the numbers are comparable.

Usage:
  python3 ml/experiment_aug.py --train /downloads/karsl/c_train_v2 --test /downloads/karsl/c_test_v2 \
      --out artifacts/exp_core145 --configs base,base_aug,wide_aug --epochs 30 --seeds 1,2,3
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

N_FRAMES = 8
POSE_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
              (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]


def resample_time(feats, n_frames=N_FRAMES):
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


def load_dir(path):
    items = []
    for name in sorted(os.listdir(path)):
        if not name.endswith(".npz"):
            continue
        with np.load(os.path.join(path, name), allow_pickle=False) as z:
            items.append({
                "feats": z["features"].astype(np.float32),
                "sign_id": int(z["sign_id"]),
                "recording_id": str(z["recording_id"]),
                "signer": str(z["signer"]),
            })
    return items


# ---------------------------------------------------------------- augmentation

def mirror_feats(x):
    """Left-right mirror of the 258-column landmark block, handshape block left alone.

    Only used when the feature width is exactly 258 (v1 contract), because the derived handshape
    block would no longer match the mirrored landmarks.
    """
    out = x.copy()
    pose = out[:, :132].reshape(-1, 33, 4)
    left = out[:, 132:195].reshape(-1, 21, 3)
    right = out[:, 195:258].reshape(-1, 21, 3)
    pose[:, :, 0] *= -1.0
    for a, b in POSE_PAIRS:
        pose[:, [a, b]] = pose[:, [b, a]]
    left, right = right, left
    left[:, :, 0] *= -1.0
    right[:, :, 0] *= -1.0
    out[:, :132] = pose.reshape(-1, 132)
    out[:, 132:195] = left.reshape(-1, 63)
    out[:, 195:258] = right.reshape(-1, 63)
    return out


X_IDX = np.array([i for i in range(132) if i % 4 == 0] + [i for i in range(132, 258) if (i - 132) % 3 == 0])
Y_IDX = np.array([i for i in range(132) if i % 4 == 1] + [i for i in range(132, 258) if (i - 132) % 3 == 1])


def augment(x, rng, strength=1.0):
    """One training view of a clip.

    Time warp and frame dropout attack tempo, which differs a lot between signers. Rotation and
    scale attack camera placement and body size. Jitter attacks landmark noise. None of it
    changes the sign.
    """
    n = x.shape[0]
    if rng.random() < 0.5:                      # time warp
        lo_w, hi_w = 1.0 - 0.3 * strength, 1.0 + 0.35 * strength
        keep = max(2, int(round(n * rng.uniform(lo_w, hi_w))))
        idx = np.linspace(0, n - 1, keep)
        x = np.stack([x[int(round(i))] for i in idx])
        n = x.shape[0]
    if n > 3 and rng.random() < 0.3:            # frame dropout
        drop = rng.integers(1, max(2, n // 4) + 1)
        keep = np.sort(rng.choice(n, size=max(2, n - drop), replace=False))
        x = x[keep]
        n = x.shape[0]
    x = x.copy()
    if rng.random() < 0.5:                      # rotation about the body frame origin
        lim = 14 * strength
        th = np.deg2rad(rng.uniform(-lim, lim))
        c, s = np.cos(th), np.sin(th)
        xi, yi = X_IDX, Y_IDX
        xs, ys = x[:, xi].copy(), x[:, yi].copy()
        x[:, xi] = c * xs - s * ys
        x[:, yi] = s * xs + c * ys
    if rng.random() < 0.5:                      # uniform scale
        x[:, :258] *= rng.uniform(1.0 - 0.12 * strength, 1.0 + 0.12 * strength)
    if rng.random() < 0.7:                      # landmark jitter
        x[:, :258] += rng.normal(0, rng.uniform(0.004, 0.018) * strength, size=x[:, :258].shape).astype(np.float32)
    return resample_time(x.astype(np.float32), N_FRAMES)


# ---------------------------------------------------------------- model

class SignNet(nn.Module):
    def __init__(self, feat_dim, n_classes, hidden=128, layers=2, dropout=0.2, pooling="attn"):
        super().__init__()
        self.input_norm = nn.LayerNorm(feat_dim)
        self.gru = nn.GRU(feat_dim, hidden, num_layers=layers, batch_first=True,
                          bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.pooling = pooling
        if pooling == "attn":
            self.att = nn.Linear(2 * hidden, 1)
            head_in = 2 * hidden
        else:
            head_in = 4 * hidden
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(head_in, n_classes))

    def forward(self, x):
        h, _ = self.gru(self.input_norm(x))
        if self.pooling == "attn":
            w = torch.softmax(self.att(h).squeeze(-1), dim=1).unsqueeze(-1)
            pooled = (h * w).sum(dim=1)
        else:
            att = torch.softmax(self.att(h).squeeze(-1), dim=1).unsqueeze(-1)
            pooled = torch.cat([(h * att).sum(dim=1), h.mean(dim=1)], dim=1)
        return self.head(pooled)


def make_batch(clips, idxs, train, rng, train_strength=1.0):
    xs = []
    for i in idxs:
        f = clips[i]["feats"]
        xs.append(augment(f, rng, train_strength) if train else resample_time(f, N_FRAMES))
    return torch.from_numpy(np.stack(xs))


def evaluate(model, clips, idxs, label_of, batch=128):
    model.eval()
    top1 = top5 = 0
    with torch.no_grad():
        for start in range(0, len(idxs), batch):
            chunk = idxs[start:start + batch]
            x = make_batch(clips, chunk, False, None)
            logits = model(x)
            k = min(5, logits.shape[1])
            top = logits.topk(k, dim=1).indices
            for row, i in enumerate(chunk):
                y = label_of[clips[i]["sign_id"]]
                top1 += int(top[row, 0].item() == y)
                top5 += int((top[row] == y).any().item())
    n = max(len(idxs), 1)
    return top1 / n, top5 / n


def softmax_probs(model, clips, idxs, batch=128):
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(idxs), batch):
            chunk = idxs[start:start + batch]
            out.append(torch.softmax(model(make_batch(clips, chunk, False, None)), dim=1).numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, 1), dtype=np.float32)


def train_one(cfg, train_clips, tr_idx, va_idx, te_idx, label_of, n_classes, feat_dim, seed, epochs):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = dict(cfg, name=cfg.get("name", "?"))
    model = SignNet(feat_dim, n_classes, hidden=cfg["hidden"], layers=cfg["layers"],
                    dropout=cfg["dropout"], pooling=cfg["pooling"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    best = (-1.0, None, 0)
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(tr_idx))
        for start in range(0, len(order), cfg["batch_size"]):
            idxs = [tr_idx[j] for j in order[start:start + cfg["batch_size"]]]
            if len(idxs) < 2:
                continue
            x = make_batch(train_clips, idxs, cfg["augment"], rng, cfg.get("strength", 1.0))
            y = torch.tensor([label_of[train_clips[i]["sign_id"]] for i in idxs], dtype=torch.long)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        v1, v5 = evaluate(model, train_clips, va_idx, label_of)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(json.dumps({"config": cfg.get("name", "?"), "seed": seed, "epoch": epoch,
                              "val_top1": round(v1, 4), "val_top5": round(v5, 4)}), flush=True)
        if v1 > best[0]:
            best = (v1, {k: v.clone() for k, v in model.state_dict().items()}, epoch)
    model.load_state_dict(best[1])
    return model, best[0], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs", default="base,base_aug,wide_aug")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--train-signers", default="", help="comma list; empty means every signer in --train")
    args = ap.parse_args()

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    os.makedirs(args.out, exist_ok=True)

    train_clips = load_dir(args.train)
    test_clips = load_dir(args.test)
    if args.train_signers:
        keep = {s.strip() for s in args.train_signers.split(",") if s.strip()}
        train_clips = [c for c in train_clips if c["signer"] in keep]
    feat_dim = int(train_clips[0]["feats"].shape[1])
    sign_ids = sorted({c["sign_id"] for c in train_clips})
    label_of = {sid: i for i, sid in enumerate(sign_ids)}
    unseen = {c["sign_id"] for c in test_clips} - set(sign_ids)
    te_idx = [i for i, c in enumerate(test_clips) if c["sign_id"] in label_of]

    # validation split from the training signers only, stratified by sign
    rng = np.random.default_rng(7)
    by_sign = {}
    for i, c in enumerate(train_clips):
        by_sign.setdefault(c["sign_id"], []).append(i)
    tr_idx, va_idx = [], []
    for sid, rows in by_sign.items():
        rows = list(rng.permutation(rows))
        k = max(1, int(round(len(rows) * args.val_frac))) if len(rows) > 3 else 0
        va_idx.extend(rows[:k])
        tr_idx.extend(rows[k:])

    meta = {
        "train_dir": args.train, "test_dir": args.test, "feat_dim": feat_dim,
        "n_train_clips": len(train_clips), "n_train_fit": len(tr_idx), "n_train_val": len(va_idx),
        "n_test_clips": len(test_clips), "n_test_scored": len(te_idx),
        "n_classes": len(sign_ids),
        "train_signers": sorted({c["signer"] for c in train_clips}),
        "test_signers": sorted({c["signer"] for c in test_clips}),
        "test_classes_unseen_in_train": len(unseen),
        "epochs": args.epochs, "seeds": args.seeds,
    }
    print(json.dumps(meta), flush=True)

    presets = {
        "base":      dict(hidden=128, layers=2, dropout=0.2, pooling="attn", lr=3e-3, weight_decay=1e-4, batch_size=64, label_smoothing=0.05, augment=False),
        "base_aug":  dict(hidden=128, layers=2, dropout=0.2, pooling="attn", lr=3e-3, weight_decay=1e-4, batch_size=64, label_smoothing=0.05, augment=True),
        "base_hard": dict(hidden=128, layers=2, dropout=0.2, pooling="attn", lr=3e-3, weight_decay=1e-4, batch_size=64, label_smoothing=0.05, augment=True, strength=2.0),
        "base_hard3": dict(hidden=128, layers=2, dropout=0.2, pooling="attn", lr=3e-3, weight_decay=1e-4, batch_size=64, label_smoothing=0.05, augment=True, strength=3.0),
        "hard_lr5":  dict(hidden=128, layers=2, dropout=0.2, pooling="attn", lr=5e-3, weight_decay=1e-4, batch_size=64, label_smoothing=0.05, augment=True, strength=2.0),
        "hard_lr1":  dict(hidden=128, layers=2, dropout=0.2, pooling="attn", lr=1e-3, weight_decay=1e-4, batch_size=64, label_smoothing=0.05, augment=True, strength=2.0),
        "wide_aug":  dict(hidden=192, layers=2, dropout=0.3, pooling="attn", lr=2e-3, weight_decay=3e-4, batch_size=64, label_smoothing=0.08, augment=True),
        "wide_aug_mean": dict(hidden=192, layers=2, dropout=0.3, pooling="mean", lr=2e-3, weight_decay=3e-4, batch_size=64, label_smoothing=0.08, augment=True),
        "wide_aug_lowlr": dict(hidden=192, layers=2, dropout=0.3, pooling="attn", lr=1e-3, weight_decay=3e-4, batch_size=64, label_smoothing=0.08, augment=True),
    }
    seeds = [int(s) for s in args.seeds.split(",")]
    results = []
    for name in args.configs.split(","):
        cfg = dict(presets[name], name=name)
        probs, chosen = [], []
        for seed in seeds:
            t0 = time.time()
            model, val_top1, epoch = train_one(cfg, train_clips, tr_idx, va_idx, te_idx,
                                               label_of, len(sign_ids), feat_dim, seed, args.epochs)
            p = softmax_probs(model, test_clips, te_idx)
            probs.append(p)
            y = np.array([label_of[test_clips[i]["sign_id"]] for i in te_idx])
            pred = p.argmax(1)
            top5 = np.argsort(-p, axis=1)[:, :5]
            who_arr = np.array([str(test_clips[i].get("signer", "?")) for i in te_idx])
            per_signer = {}
            for s in sorted(set(who_arr.tolist())):
                m = who_arr == s
                per_signer[s] = {
                    "n": int(m.sum()),
                    "top1": round(float((pred[m] == y[m]).mean()), 4),
                    "top5": round(float((top5[m] == y[m, None]).any(1).mean()), 4),
                }
            rec = {
                "config": name, "seed": seed, "chosen_epoch": epoch,
                "val_top1_train_signers": round(val_top1, 4),
                "test_top1": round(float((pred == y).mean()), 4),
                "test_top5": round(float((top5 == y[:, None]).any(1).mean()), 4),
                "per_signer": per_signer,
                "seconds": round(time.time() - t0, 1),
            }
            print(json.dumps(rec), flush=True)
            results.append(rec)
            torch.save({"state_dict": model.state_dict(), "sign_ids": sign_ids, "feat_dim": feat_dim},
                       os.path.join(args.out, f"{name}_s{seed}.pt"))
        if len(probs) > 1:
            mean_p = np.mean(np.stack(probs), axis=0)
            y = np.array([label_of[test_clips[i]["sign_id"]] for i in te_idx])
            pred = mean_p.argmax(1)
            top5 = np.argsort(-mean_p, axis=1)[:, :5]
            rec = {
                "config": name + f"_ens{len(probs)}", "seed": None, "chosen_epoch": None,
                "val_top1_train_signers": None,
                "test_top1": round(float((pred == y).mean()), 4),
                "test_top5": round(float((top5 == y[:, None]).any(1).mean()), 4),
                "seconds": None,
            }
            print(json.dumps(rec), flush=True)
            results.append(rec)

    who = args.train_signers.replace(",", "") or "all"
    tag = f"results_{args.configs.replace(',', '-')}_s{args.seeds.replace(',', '-')}_tr{who}.json"
    with open(os.path.join(args.out, tag), "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "results": results}, fh, indent=2)
    print("wrote", os.path.join(args.out, tag))


if __name__ == "__main__":
    main()
