"""Import clips recorded by web/record.html into the training pipeline's npz format.

The recording page exports JSON; training reads npz clips with `features`, `sign_id`, `signer`,
`recording_id`, `source_frames` and `split`. This is the bridge, so a new signer's clips land in
the same format as KArSL's without anyone hand-editing files.

Checks that matter, because a bad clip is worse than a missing one:
  - the feature width must match the base contract (258)
  - a clip must have at least a few frames and some movement
  - a sign id must exist in the label list
Everything rejected is listed with the reason instead of silently dropped.

Usage:
  python3 ml/import_recordings.py --json clips.json --out /downloads/karsl/recorded \
      --split train --signer-prefix rec
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LABELS = os.path.join(ROOT, "models", "karsl502_labels.json")
BASE_FEAT_DIM = 258


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(text)).strip("-") or "unknown"


def motion(frames: np.ndarray) -> float:
    if frames.shape[0] < 2:
        return 0.0
    return float(np.abs(np.diff(frames, axis=0)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, nargs="+", help="one or more exports from the page")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train", choices=["train", "test", "val"])
    ap.add_argument("--signer-prefix", default="rec", help="keeps recorded signers distinct from 01-03")
    ap.add_argument("--labels", default=DEFAULT_LABELS)
    ap.add_argument("--min-frames", type=int, default=4)
    ap.add_argument("--min-motion", type=float, default=0.0005)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(args.labels, encoding="utf-8") as fh:
        labels = json.load(fh)
    n_labels = len(labels["AR_WORDS"])
    os.makedirs(args.out, exist_ok=True)

    written, rejected = 0, []
    for path in args.json:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        if payload.get("format") != "signbridge-recordings-v1":
            raise SystemExit(f"{path}: not a recording page export")
        consent = payload.get("consent") or {}
        if not consent.get("accepted"):
            raise SystemExit(
                f"{path}: no accepted consent recorded, refusing to import. "
                "The contributor must tick the consent box before recording."
            )
        for i, clip in enumerate(payload.get("clips", [])):
            frames = np.asarray(clip.get("frames", []), dtype=np.float32)
            sign_id = int(clip.get("sign_id", 0) or 0)
            reason = None
            if frames.ndim != 2 or frames.shape[1] != BASE_FEAT_DIM:
                reason = f"feature width {frames.shape[1:] if frames.ndim > 1 else frames.shape}"
            elif frames.shape[0] < args.min_frames:
                reason = f"only {frames.shape[0]} frames"
            elif not 1 <= sign_id <= n_labels:
                reason = f"sign id {sign_id} outside 1..{n_labels}"
            elif motion(frames) < args.min_motion:
                reason = "no movement"
            if reason:
                rejected.append({"file": os.path.basename(path), "clip": i, "reason": reason})
                continue
            signer = f"{args.signer_prefix}{_slug(clip.get('signer', 'unknown'))}"
            recording_id = f"rec-{signer}-{sign_id:03d}-{i:04d}"
            if not args.dry_run:
                np.savez_compressed(
                    os.path.join(args.out, recording_id + ".npz"),
                    features=frames, sign_id=sign_id, signer=signer,
                    recording_id=recording_id, source_frames=frames.shape[0],
                    split=args.split,
                )
            written += 1

    print(json.dumps({"written": written, "rejected": len(rejected),
                      "out": args.out, "dry_run": args.dry_run,
                      "rejected_detail": rejected[:20]}, indent=2))
    if written:
        existing = len(glob.glob(os.path.join(args.out, "*.npz")))
        print(f"{existing} clips now in {args.out}")


if __name__ == "__main__":
    main()
