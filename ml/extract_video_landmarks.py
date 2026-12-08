"""Extract the same 258-dim landmark features from plain video files.

extract_landmarks.py reads KArSL's frame-shard layout. Other datasets ship ordinary
`.mp4` clips, so this reads those instead and writes the identical npz contract:

    features       (T, 258) float32
    signer         str, the volunteer id taken from the filename
    sign_id        int, index into the sorted word list
    recording_id   str, the file stem
    source_frames  int, frames in the source video
    split          str, empty (the caller decides the split)

Layout expected under --root:  <word>/<signer>-<rep>.mp4  (the ASL 20-Words naming).
Any other name is accepted too; the signer is the part before the first "-", or the
whole stem when there is no dash.

Usage:
  python3 ml/extract_video_landmarks.py --root /downloads/asl20/Full\\ Data \\
      --out /downloads/asl20/pose --models /downloads/models --frames 8
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2  # noqa: E402

from extract_landmarks import frame_features, FEAT_DIM  # noqa: E402


def read_frames(path, n_frames):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None, 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames = []
    if total > 0:
        idx = np.linspace(0, max(total - 1, 0), n_frames).round().astype(int)
        wanted = set(int(i) for i in idx)
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i in wanted:
                frames.append(frame)
            i += 1
    else:
        # unknown length: read everything, then sample
        allf = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            allf.append(frame)
        total = len(allf)
        if allf:
            idx = np.linspace(0, len(allf) - 1, n_frames).round().astype(int)
            frames = [allf[int(i)] for i in idx]
    cap.release()
    return frames, total


def process(args):
    path, out_dir, models, n_frames = args
    frames, total = read_frames(path, n_frames)
    if not frames:
        return {"path": path, "error": "unreadable"}
    feats, present = [], []
    for img in frames:
        f, p = frame_features(img, models)
        feats.append(f)
        present.append(p)
    feats = np.stack(feats).astype(np.float32)
    pose_hits = sum(1 for p in present if p["pose"])
    if pose_hits < max(2, len(frames) // 2):
        return {"path": path, "error": "no pose in most frames", "pose_hits": pose_hits}

    rel = os.path.relpath(path, os.path.dirname(os.path.dirname(path)))
    word = os.path.basename(os.path.dirname(path))
    stem = os.path.splitext(os.path.basename(path))[0]
    signer = stem.split("-")[0] or stem
    out_path = os.path.join(out_dir, f"{word}__{stem}.npz")
    np.savez_compressed(
        out_path,
        features=feats,
        signer=signer,
        sign_id=-1,
        recording_id=stem,
        source_frames=int(total),
        split="",
        present=np.array([p["pose"] for p in present]),
    )
    return {"path": path, "out": out_path, "frames": int(total), "kept": len(frames), "pose_hits": pose_hits}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="directory holding <word>/*.mp4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=os.environ.get("SIGNBRIDGE_MP_MODELS", "/downloads/models"))
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.root, "**", "*.mp4"), recursive=True))
    if args.limit:
        files = files[: args.limit]
    words = sorted({os.path.basename(os.path.dirname(f)) for f in files})
    word_index = {w: i for i, w in enumerate(words)}
    print(f"{len(files)} clips over {len(words)} words", flush=True)

    jobs = [(f, args.out, args.models, args.frames) for f in files]
    done, errors = 0, []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(process, jobs):
            if "error" in res:
                errors.append(res)
            else:
                # stamp the word id from the folder name
                z = dict(np.load(res["out"], allow_pickle=False))
                word = os.path.basename(os.path.dirname(res["path"]))
                np.savez_compressed(res["out"], **{**z, "sign_id": word_index[word]})
                done += 1
            if (done + len(errors)) % 100 == 0:
                print(f"  {done} ok, {len(errors)} failed", flush=True)

    meta = {
        "words": words,
        "clips": done,
        "failed": len(errors),
        "errors": errors[:20],
        "frames_per_clip": args.frames,
        "feat_dim": FEAT_DIM,
        "root": args.root,
    }
    with open(os.path.join(args.out, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    print(f"done: {done} clips, {len(errors)} failed -> {args.out}")


if __name__ == "__main__":
    main()
