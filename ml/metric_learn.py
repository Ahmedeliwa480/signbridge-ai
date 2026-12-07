"""Metric learning instead of softmax: cluster by sign, not by signer.

The plain classifier is 99 to 100 percent accurate on the signers it trained on and about 48
percent on a new one, which is what memorising people looks like. A supervised contrastive loss
changes the objective: instead of pushing each clip toward a class logit, it pulls clips of the
same sign together and pushes different signs apart in an embedding space, then classifies by
nearest class prototype. Nothing in that objective rewards a signer-specific shortcut, so it is the
most plausible single change that could generalise better across people.

Protocol is identical to `ml/experiment_aug.py`: same features, same held-out signers, same
validation split carved from the training signers, one score per seed on the held-out clips.

Usage:
  python3 ml/metric_learn.py --train /downloads/karsl/c_train_v2 --test /downloads/karsl/c_test_v2 \
      --out artifacts/metric_h02.json --epochs 30 --seeds 1,2,3
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_aug import N_FRAMES, augment, load_dir, resample_time  # noqa: E402


class Encoder(nn.Module):
    def __init__(self, feat_dim, hidden=128, layers=2, dropout=0.2):
        super().__init__()
        self.input_norm = nn.LayerNorm(feat_dim)
        self.gru = nn.GRU(feat_dim, hidden, num_layers=layers, batch_first=True,
                          bidirectional=True, dropout=dropout)
        self.att = nn.Linear(2 * hidden, 1)
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 128))

    def forward(self, x):
        h, _ = self.gru(self.input_norm(x))
        w = torch.softmax(self.att(h).squeeze(-1), dim=1).unsqueeze(-1)
        pooled = (h * w).sum(dim=1)
        return F.normalize(self.proj(pooled), dim=1)


def supcon_loss(z, y, temperature=0.1):
    """Supervised contrastive loss (Khosla et al.) over one batch."""
    sim = (z @ z.t()) / temperature
    n = z.shape[0]
    eye = torch.eye(n, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    pos = (y[:, None] == y[None, :]) & ~eye
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_count = pos.sum(1)
    valid = pos_count > 0
    if not valid.any():
        return torch.zeros((), requires_grad=True)
    loss = -(log_prob * pos).sum(1)[valid] / pos_count[valid]
    return loss.mean()


def embed(model, clips, idxs, batch=128):
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(idxs), batch):
            chunk = idxs[start:start + batch]
            x = torch.from_numpy(np.stack([resample_time(clips[i]["feats"], N_FRAMES) for i in chunk]))
            out.append(model(x).numpy())
    return np.concatenate(out, axis=0)


def score(model, train_clips, tr_idx, te_clips, te_idx, label_of):
    """Nearest class prototype, cosine similarity, prototypes from the training clips."""
    Ztr = embed(model, train_clips, tr_idx)
    ytr = np.array([label_of[train_clips[i]["sign_id"]] for i in tr_idx])
    classes = np.unique(ytr)
    P = np.stack([Ztr[ytr == c].mean(0) for c in classes])
    P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-8
    Zte = embed(model, te_clips, te_idx)
    sims = Zte @ P.T
    order = np.argsort(-sims, axis=1)
    yte = np.array([label_of[te_clips[i]["sign_id"]] for i in te_idx])
    top1 = float((classes[order[:, 0]] == yte).mean())
    k = min(5, len(classes))
    top5 = float(np.mean([yte[i] in classes[order[i, :k]] for i in range(len(yte))]))
    return top1, top5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--classes-per-batch", type=int, default=8)
    ap.add_argument("--samples-per-class", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--val-frac", type=float, default=0.15)
    args = ap.parse_args()

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    train_clips = load_dir(args.train)
    test_clips = load_dir(args.test)
    feat_dim = int(train_clips[0]["feats"].shape[1])
    sign_ids = sorted({c["sign_id"] for c in train_clips})
    label_of = {s: i for i, s in enumerate(sign_ids)}
    test_clips = [c for c in test_clips if c["sign_id"] in label_of]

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
    te_idx = list(range(len(test_clips)))

    meta = {"train": args.train, "test": args.test, "feat_dim": feat_dim,
            "n_train_fit": len(tr_idx), "n_val": len(va_idx), "n_test": len(te_idx),
            "n_classes": len(sign_ids),
            "train_signers": sorted({c["signer"] for c in train_clips}),
            "test_signers": sorted({c["signer"] for c in test_clips})}
    print(json.dumps(meta), flush=True)

    tr_by_class = {}
    for i in tr_idx:
        tr_by_class.setdefault(train_clips[i]["sign_id"], []).append(i)
    classes = [s for s, rows in tr_by_class.items() if len(rows) >= 2]

    results = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        arng = np.random.default_rng(seed)
        model = Encoder(feat_dim)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        steps = max(1, len(tr_idx) // (args.classes_per_batch * args.samples_per_class))
        for epoch in range(1, args.epochs + 1):
            model.train()
            for _ in range(steps):
                picked = arng.choice(len(classes), size=min(args.classes_per_batch, len(classes)),
                                     replace=False)
                xs, ys = [], []
                for ci in picked:
                    rows = tr_by_class[classes[ci]]
                    take = arng.choice(len(rows), size=min(args.samples_per_class, len(rows)),
                                       replace=False)
                    for t in take:
                        xs.append(augment(train_clips[rows[t]]["feats"], arng, 1.0))
                        ys.append(label_of[train_clips[rows[t]]["sign_id"]])
                x = torch.from_numpy(np.stack(xs))
                y = torch.tensor(ys, dtype=torch.long)
                z = model(x)
                loss = supcon_loss(z, y)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()
            if epoch % 5 == 0 or epoch == 1:
                v1, v5 = score(model, train_clips, tr_idx, train_clips, va_idx, label_of)
                print(json.dumps({"seed": seed, "epoch": epoch, "val_top1": round(v1, 4)}), flush=True)

        t1, t5 = score(model, train_clips, tr_idx, test_clips, te_idx, label_of)
        rec = {"seed": seed, "test_top1": round(t1, 4), "test_top5": round(t5, 4)}
        print(json.dumps(rec), flush=True)
        results.append(rec)

    mean = {k: round(float(np.mean([r[k] for r in results])), 4) for k in ("test_top1", "test_top5")}
    print(json.dumps({"mean": mean}), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "results": results, "mean": mean}, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
