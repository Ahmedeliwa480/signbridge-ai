"""Extract 258-dim landmark features from the 145-sign KArSL clip set.

This is a thin driver around the repo's existing extractor, not a new one:

  * frame reading   -> extract_video_landmarks.read_frames (same .mp4 path)
  * per-frame feats -> extract_landmarks.frame_features (258 dims: pose 132,
                       left hand 63, right hand 63, shoulder-normalised)

The only thing it adds is labelling from metadata.csv instead of the filename,
because this dataset names clips "<gloss>_01.mp4" and carries the signer in the CSV.

Output: one .npz per clip in the same contract train.py reads
(features, signer, sign_id, recording_id, source_frames, split, present).

Usage:
  python3 ml/extract_karsl145.py --manifest /downloads/karsl/manifest.csv \
      --out /downloads/karsl/pose --models /downloads/models --frames 16
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from extract_landmarks import frame_features, FEAT_DIM  # noqa: E402
from extract_video_landmarks import read_frames  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=os.environ.get("SIGNBRIDGE_MP_MODELS", "/downloads/models"))
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-seconds", type=float, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    with open(args.manifest, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if args.limit:
        rows = rows[: args.limit]

    glosses = sorted({r["gloss"] for r in rows})
    sign_index = {g: i for i, g in enumerate(glosses)}
    print(f"{len(rows)} clips, {len(glosses)} glosses", flush=True)

    t0 = time.time()
    ok, failed = 0, []
    for i, r in enumerate(rows, 1):
        out_path = os.path.join(args.out, f"karsl{r['karsl_id'].zfill(3)}_t{r['take_index']}.npz")
        if os.path.exists(out_path):
            ok += 1
            continue
        frames, total = read_frames(r["path"], args.frames)
        if not frames:
            failed.append({"path": r["path"], "error": "unreadable"})
            continue
        feats, present = [], []
        for img in frames:
            f, p = frame_features(img, args.models)
            feats.append(f)
            present.append(p)
        feats = np.stack(feats).astype(np.float32)
        pose_hits = sum(1 for p in present if p["pose"])
        if pose_hits < max(2, len(frames) // 2):
            failed.append({"path": r["path"], "error": "no pose in most frames",
                           "pose_hits": pose_hits})
            continue
        np.savez_compressed(
            out_path,
            features=feats,
            signer=str(r["signer"]),
            sign_id=sign_index[r["gloss"]],
            recording_id=f"karsl{r['karsl_id']}_t{r['take_index']}",
            source_frames=int(total),
            split=str(r["split"]),
            present=np.array([p["pose"] for p in present]),
            left=np.array([p["left"] for p in present]),
            right=np.array([p["right"] for p in present]),
            gloss=r["gloss"],
            karsl_id=int(r["karsl_id"]),
            take_index=int(r["take_index"]),
            duration_s=float(r["duration_s"]),
            csv_frames=int(r["frames"]),
        )
        ok += 1
        if args.max_seconds and (time.time() - t0) > args.max_seconds:
            print(f"  time budget reached at {i}/{len(rows)}", flush=True)
            break
        if i % 50 == 0:
            el = time.time() - t0
            print(f"  {i}/{len(rows)}  {ok} ok  {len(failed)} failed  "
                  f"{el:.0f}s  eta {el / i * (len(rows) - i):.0f}s", flush=True)

    meta = {
        "glosses": glosses,
        "clips": ok,
        "failed": len(failed),
        "errors": failed[:20],
        "frames_per_clip": args.frames,
        "feat_dim": FEAT_DIM,
        "manifest": args.manifest,
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1, ensure_ascii=False)
    print(f"done: {ok} clips, {len(failed)} failed -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
