"""Self-supervised pretraining on unlabelled landmark clips, then fine-tune on labels.

Why: the classifier memorises the two signers it trains on. Labels are the scarce thing, not video.
KArSL has 19,053 landmark clips across three signers, and the labels of the third signer are what
must stay out of training, not the video. Pretraining an encoder with a contrastive objective on
unlabelled clips teaches it what a body doing a sign looks like before it ever sees a class, and
then a small labelled fine-tune has less to memorise.

Two modes, and the difference matters for what can be claimed:

  --signers 01,02     the fair held-out claim: no clip of the test signer touches the encoder.
  --signers 01,02,03  transductive: the target signer's unlabelled clips are used, which matches
                      deployment (the app collects the user's own clips at onboarding) but is not
                      a cold-start number and must be labelled as such.

Pretraining is staged so it fits in short runs: pass --epochs N per invocation with the same --out
and it resumes from the checkpoint it wrote.

Usage:
  python3 ml/ssl_pretrain.py pretrain --dirs /downloads/karsl/v2_train /downloads/karsl/v2_test \
      --signers 01,02 --epochs 5 --out artifacts/ssl_a.pt
  python3 ml/ssl_pretrain.py finetune --encoder artifacts/ssl_a.pt \
      --train /downloads/karsl/c_train_v2_s12 --test /downloads/karsl/c_test_v2_s3 \
      --epochs 30 --seeds 1,2,3 --out artifacts/ssl_ft_h03.json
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
from metric_learn import Encoder, embed  # noqa: E402


def nt_xent(z1, z2, temperature=0.2):
    """Contrastive loss over two views of the same batch."""
    n = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)
    sim = (z @ z.t()) / temperature
    eye = torch.eye(2 * n, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)])
    return F.cross_entropy(sim, targets)


def cmd_pretrain(args):
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    keep = {s.strip() for s in args.signers.split(",") if s.strip()}
    clips = []
    for d in args.dirs:
        for c in load_dir(d):
            if not keep or c["signer"] in keep:
                clips.append(c)
    feat_dim = int(clips[0]["feats"].shape[1])
    print(json.dumps({"clips": len(clips), "signers": sorted({c['signer'] for c in clips}),
                      "feat_dim": feat_dim, "epochs_this_run": args.epochs}), flush=True)

    model = Encoder(feat_dim)
    start_epoch = 0
    if os.path.exists(args.out):
        ckpt = torch.load(args.out, map_location="cpu")
        model.load_state_dict(ckpt["encoder"])
        start_epoch = int(ckpt.get("epoch", 0))
        print(json.dumps({"resumed_from_epoch": start_epoch}), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(1000 + start_epoch)
    for epoch in range(start_epoch + 1, start_epoch + args.epochs + 1):
        model.train()
        order = rng.permutation(len(clips))
        total = 0.0
        for start in range(0, len(order), args.batch):
            idx = order[start:start + args.batch]
            if len(idx) < 4:
                continue
            v1 = np.stack([augment(clips[i]["feats"], rng, 1.0) for i in idx])
            v2 = np.stack([augment(clips[i]["feats"], rng, 1.0) for i in idx])
            x = torch.from_numpy(np.concatenate([v1, v2], axis=0))
            z = model(x)
            loss = nt_xent(z[:len(idx)], z[len(idx):])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss) * len(idx)
        print(json.dumps({"epoch": epoch, "loss": round(total / max(len(order), 1), 4)}), flush=True)
        torch.save({"encoder": model.state_dict(), "epoch": epoch, "feat_dim": feat_dim,
                    "signers": sorted({c["signer"] for c in clips})}, args.out)


class Classifier(nn.Module):
    def __init__(self, encoder: Encoder, n_classes: int):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(128, n_classes)

    def forward(self, x):
        return self.head(self.encoder(x))


def cmd_finetune(args):
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    train_clips = load_dir(args.train)
    test_clips = load_dir(args.test)
    sign_ids = sorted({c["sign_id"] for c in train_clips})
    label_of = {s: i for i, s in enumerate(sign_ids)}
    test_clips = [c for c in test_clips if c["sign_id"] in label_of]
    feat_dim = int(train_clips[0]["feats"].shape[1])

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

    enc_state = torch.load(args.encoder, map_location="cpu")["encoder"]
    results = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        torch.manual_seed(seed)
        arng = np.random.default_rng(seed)
        enc = Encoder(feat_dim)
        enc.load_state_dict(enc_state)
        model = Classifier(enc, len(sign_ids))
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
        best = (-1.0, None, 0)
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = arng.permutation(len(tr_idx))
            for start in range(0, len(order), args.batch):
                pick = [tr_idx[j] for j in order[start:start + args.batch]]
                if len(pick) < 2:
                    continue
                x = torch.from_numpy(np.stack([augment(train_clips[i]["feats"], arng, 1.0) for i in pick]))
                y = torch.tensor([label_of[train_clips[i]["sign_id"]] for i in pick], dtype=torch.long)
                opt.zero_grad()
                loss_fn(model(x), y).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()
            model.eval()
            v1, _ = score_clf(model, train_clips, va_idx, label_of)
            if v1 > best[0]:
                best = (v1, {k: v.clone() for k, v in model.state_dict().items()}, epoch)
        model.load_state_dict(best[1])
        t1, t5 = score_clf(model, test_clips, list(range(len(test_clips))), label_of)
        rec = {"seed": seed, "chosen_epoch": best[2], "val_top1": round(best[0], 4),
               "test_top1": round(t1, 4), "test_top5": round(t5, 4)}
        print(json.dumps(rec), flush=True)
        results.append(rec)

    mean = {k: round(float(np.mean([r[k] for r in results])), 4) for k in ("test_top1", "test_top5")}
    print(json.dumps({"mean": mean}), flush=True)
    meta = {"encoder": args.encoder, "train": args.train, "test": args.test,
            "n_train": len(train_clips), "n_test": len(test_clips), "n_classes": len(sign_ids),
            "train_signers": sorted({c["signer"] for c in train_clips}),
            "test_signers": sorted({c["signer"] for c in test_clips}),
            "results": results, "mean": mean}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print("wrote", args.out)


def score_clf(model, clips, idxs, label_of, batch=128):
    model.eval()
    top1 = top5 = 0
    with torch.no_grad():
        for start in range(0, len(idxs), batch):
            chunk = idxs[start:start + batch]
            x = torch.from_numpy(np.stack([resample_time(clips[i]["feats"], N_FRAMES) for i in chunk]))
            logits = model(x)
            k = min(5, logits.shape[1])
            top = logits.topk(k, dim=1).indices
            for row, i in enumerate(chunk):
                y = label_of[clips[i]["sign_id"]]
                top1 += int(top[row, 0].item() == y)
                top5 += int((top[row] == y).any().item())
    n = max(len(idxs), 1)
    return top1 / n, top5 / n


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pretrain")
    p.add_argument("--dirs", nargs="+", required=True)
    p.add_argument("--signers", default="")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_pretrain)

    f = sub.add_parser("finetune")
    f.add_argument("--encoder", required=True)
    f.add_argument("--train", required=True)
    f.add_argument("--test", required=True)
    f.add_argument("--epochs", type=int, default=30)
    f.add_argument("--seeds", default="1,2,3")
    f.add_argument("--batch", type=int, default=64)
    f.add_argument("--lr", type=float, default=1e-3)
    f.add_argument("--val-frac", type=float, default=0.15)
    f.add_argument("--out", required=True)
    f.set_defaults(func=cmd_finetune)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
