"""Build the v2 feature set: base 258 landmarks plus the derived handshape block.

The base block is kept in the same order and at the same indices, so the v1 contract stays
readable and any tool that expects 258 numbers keeps working on the first 258 columns. The new
columns are appended:

  258:300  handshape block, see ml/handshape.py
  300:302  per-signer normalisation mode markers (0 = raw, 1 = signer-normalised)

Two builds are supported:

  raw          base + handshape, untouched. This is the clean test of whether finger geometry
               alone helps, with no information from the test signer.
  signer-norm  base + handshape, then each signer's clips are z-scored with statistics estimated
               from that signer's own clips. For the held-out signer those statistics come from a
               calibration set (--calib-clips), which is a few-shot calibration a real app can
               ask for at sign-up, not training data. The stats are written to a JSON file so
               serving can apply the same transform.

Usage:
  python3 ml/build_features_v2.py --src <dir> --dst <dir> --mode raw
  python3 ml/build_features_v2.py --src <dir> --dst <dir> --mode signer-norm --stats-out stats.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

import handshape


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {
            "features": z["features"].astype(np.float32),
            "sign_id": int(z["sign_id"]),
            "signer": str(z["signer"]),
            "recording_id": str(z["recording_id"]),
            "source_frames": int(z["source_frames"]),
            "split": str(z["split"]) if "split" in z.files else "",
        }


def build(src, dst, mode, calib_clips=0, stats_out=None, seed=7, stats_from=None):
    os.makedirs(dst, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(src, "*.npz")))
    if not paths:
        raise SystemExit(f"no clips in {src}")

    stats = {}
    if mode == "signer-norm":
        stat_paths = sorted(glob.glob(os.path.join(stats_from, "*.npz"))) if stats_from else paths
        by_signer = {}
        for p in stat_paths:
            d = load(p)
            by_signer.setdefault(d["signer"], []).append(p)
        rng = np.random.default_rng(seed)
        for signer, signer_paths in sorted(by_signer.items()):
            pick = signer_paths
            if calib_clips and len(pick) > calib_clips:
                pick = [signer_paths[i] for i in
                        rng.choice(len(signer_paths), calib_clips, replace=False)]
            rows = []
            for p in pick:
                rows.append(handshape.augment(load(p)["features"]))
            stacked = np.concatenate(rows, axis=0)
            stats[signer] = {
                "mean": np.round(stacked.mean(0), 5).tolist(),
                "std": np.round(np.maximum(stacked.std(0), 1e-3), 5).tolist(),
                "clips_used": len(pick),
            }
        print(f"signer stats from {sum(v['clips_used'] for v in stats.values())} clips")

    written = 0
    for p in paths:
        d = load(p)
        feats = handshape.augment(d["features"])
        flag = 0.0
        if mode == "signer-norm" and d["signer"] in stats:
            s = stats[d["signer"]]
            feats = (feats - np.asarray(s["mean"], dtype=np.float32)) / np.asarray(
                s["std"], dtype=np.float32)
            flag = 1.0
        marker = np.full((feats.shape[0], 2), flag, dtype=np.float32)
        feats = np.concatenate([feats, marker], axis=1)
        out = os.path.join(dst, os.path.basename(p))
        np.savez_compressed(
            out, features=feats.astype(np.float32), sign_id=d["sign_id"],
            signer=d["signer"], recording_id=d["recording_id"],
            source_frames=d["source_frames"], split=d["split"],
        )
        written += 1
        if written % 2000 == 0:
            print(f"  {written}/{len(paths)}", flush=True)

    if stats_out and stats:
        with open(stats_out, "w", encoding="utf-8") as fh:
            json.dump({"mode": mode, "signers": stats}, fh)
        print("wrote", stats_out)
    print(f"built {written} clips into {dst}, feature dim "
          f"{feats.shape[1]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--mode", choices=["raw", "signer-norm"], default="raw")
    ap.add_argument("--calib-clips", type=int, default=0,
                    help="per-signer clips used to estimate normalisation stats (0 = all)")
    ap.add_argument("--stats-out", default=None)
    ap.add_argument("--stats-from", default=None,
                    help="estimate signer statistics from this directory instead of --src")
    args = ap.parse_args()
    build(args.src, args.dst, args.mode, args.calib_clips, args.stats_out,
          stats_from=args.stats_from)


if __name__ == "__main__":
    main()
