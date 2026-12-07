"""Onboarding adaptation: can a few unlabelled clips from the new signer lift the held-out score?

The product situation is not a cold start. A new user records a handful of practice clips before
using the app, and those clips carry no labels. If adapting on them, with no labels at all, moves
top-1 on that person's later clips, then onboarding calibration is a real lever that does not
depend on recruiting anyone.

Two methods, both unsupervised:

  tent        update only the LayerNorm affine parameters to minimise prediction entropy, the
              standard test-time adaptation baseline. Cheap and hard to break.
  pseudolabel predict on the calibration clips, keep the confident ones, fine-tune on those
              pseudo-labels, and repeat once.

Honesty rules: the calibration clips are disjoint from the evaluation clips, no labels from the
held-out signer are used anywhere, and the evaluation set is scored once per configuration. The
baseline is the same model scored on the same evaluation clips before any adaptation.

Usage:
  python3 ml/adapt.py --weights artifacts/exp_core145/base_hard_s1.pt \
      --test /downloads/karsl/c_test_v2 --calib 50 --out artifacts/adapt_h02.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_aug import N_FRAMES, SignNet, augment, load_dir, resample_time  # noqa: E402


def batches(clips, idxs, bs=64):
    for start in range(0, len(idxs), bs):
        yield idxs[start:start + bs]


def logits_of(model, clips, idxs):
    model.eval()
    out = []
    with torch.no_grad():
        for chunk in batches(clips, idxs):
            x = torch.from_numpy(np.stack([resample_time(clips[i]["feats"], N_FRAMES) for i in chunk]))
            out.append(model(x))
    return torch.cat(out, dim=0) if out else torch.zeros((0, 1))


def score(model, clips, idxs, label_of):
    logits = logits_of(model, clips, idxs)
    y = torch.tensor([label_of[clips[i]["sign_id"]] for i in idxs], dtype=torch.long)
    top = logits.topk(min(5, logits.shape[1]), dim=1).indices
    return (float((top[:, 0] == y).float().mean()), float((top == y[:, None]).any(1).float().mean()))


def tent_adapt(model, clips, calib_idx, steps=20, lr=1e-3, batch=32, seed=0):
    """Entropy minimisation over LayerNorm affine parameters only."""
    params = []
    for name, p in model.named_parameters():
        if "norm" in name.lower() or "ln" in name.lower():
            p.requires_grad_(True)
            params.append(p)
        else:
            p.requires_grad_(False)
    if not params:
        return model
    opt = torch.optim.Adam(params, lr=lr)
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(steps):
        pick = rng.choice(calib_idx, size=min(batch, len(calib_idx)), replace=False)
        x = torch.from_numpy(np.stack([augment(clips[i]["feats"], rng, 0.5) for i in pick]))
        logits = model(x)
        p = torch.softmax(logits, dim=1)
        loss = -(p * torch.log(p + 1e-8)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    for p in model.parameters():
        p.requires_grad_(True)
    model.eval()
    return model


def pseudolabel_adapt(model, clips, calib_idx, rounds=2, threshold=0.5, lr=5e-4, epochs=6, seed=0):
    rng = np.random.default_rng(seed)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(rounds):
        logits = logits_of(model, clips, calib_idx)
        probs = torch.softmax(logits, dim=1)
        conf, pseudo = probs.max(1)
        keep = (conf >= threshold).nonzero().flatten().tolist()
        if len(keep) < 8:
            break
        model.train()
        for _ in range(epochs):
            sel = [keep[i] for i in rng.permutation(len(keep))]
            for chunk in batches(sel, sel, 32):
                x = torch.from_numpy(np.stack([augment(clips[calib_idx[i]]["feats"], rng, 1.0) for i in chunk]))
                y = pseudo[torch.tensor(chunk)]
                opt.zero_grad()
                loss_fn(model(x), y).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--calib", type=int, default=50, help="number of unlabelled clips used for adaptation")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    ckpt = torch.load(args.weights, map_location="cpu")
    sign_ids = ckpt["sign_ids"]
    feat_dim = ckpt["feat_dim"]
    label_of = {sid: i for i, sid in enumerate(sign_ids)}

    clips = [c for c in load_dir(args.test) if c["sign_id"] in label_of]
    results = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(clips))
        calib_idx = [int(i) for i in order[:args.calib]]
        eval_idx = [int(i) for i in order[args.calib:]]

        def fresh():
            m = SignNet(feat_dim, len(sign_ids), hidden=128, layers=2, dropout=0.2, pooling="attn")
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            return m

        base1, base5 = score(fresh(), clips, eval_idx, label_of)
        t1, t5 = score(tent_adapt(fresh(), clips, calib_idx, steps=args.steps, lr=args.lr, seed=seed), clips, eval_idx, label_of)
        p1, p5 = score(pseudolabel_adapt(fresh(), clips, calib_idx, seed=seed), clips, eval_idx, label_of)
        rec = {"seed": seed, "calib": args.calib, "tent_steps": args.steps, "tent_lr": args.lr, "eval_clips": len(eval_idx),
               "baseline_top1": round(base1, 4), "baseline_top5": round(base5, 4),
               "tent_top1": round(t1, 4), "tent_top5": round(t5, 4),
               "pseudolabel_top1": round(p1, 4), "pseudolabel_top5": round(p5, 4)}
        print(json.dumps(rec), flush=True)
        results.append(rec)

    summary = {k: round(float(np.mean([r[k] for r in results])), 4)
               for k in ("baseline_top1", "baseline_top5", "tent_top1", "tent_top5",
                         "pseudolabel_top1", "pseudolabel_top5")}
    print(json.dumps({"mean": summary}), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"weights": args.weights, "test_dir": args.test, "calib": args.calib,
                   "results": results, "mean": summary}, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
