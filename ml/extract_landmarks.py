"""Extract MediaPipe pose + hand landmarks from a KArSL-502 frame shard.

Input layout (from the public KArSL-502 RGB-frame mirrors):
    <signer>/<split>/<sign_id>/<recording_id>/frame_000001.jpg
    <signer>/<split>/<sign_id>/<recording_id>/frame_000001.json   (metadata)

Output: one .npz per recording, holding a (T, 258) float32 array plus metadata.

Feature layout per frame (258 dims):
    0:132   pose landmarks     33 x (x, y, z, visibility), normalised
    132:195 left hand          21 x (x, y, z)
    195:258 right hand         21 x (x, y, z)
Coordinates are normalised by the shoulder midpoint and shoulder width so the
model is invariant to where the signer stands and how far away the camera is.
Missing hands are zero-filled; `present` in the npz records which parts were found.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import numpy as np

os.environ.setdefault("GLOG_minloglevel", "2")

import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
from mediapipe.tasks import python as mpp  # noqa: E402
from mediapipe.tasks.python import vision  # noqa: E402

POSE_DIM = 33 * 4
HAND_DIM = 21 * 3
FEAT_DIM = POSE_DIM + 2 * HAND_DIM

_LM = {}


def _landmarkers(models_dir: str):
    if _LM:
        return _LM
    pose_opts = vision.PoseLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=os.path.join(models_dir, "pose_landmarker_lite.task")),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
    )
    hand_opts = vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=os.path.join(models_dir, "hand_landmarker.task")),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
    )
    _LM["pose"] = vision.PoseLandmarker.create_from_options(pose_opts)
    _LM["hand"] = vision.HandLandmarker.create_from_options(hand_opts)
    return _LM


def frame_features(img_bgr, models_dir: str):
    lm = _landmarkers(models_dir)
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    pose = lm["pose"].detect(mp_img)
    hands = lm["hand"].detect(mp_img)

    feat = np.zeros(FEAT_DIM, dtype=np.float32)
    if pose.pose_landmarks:
        pts = np.array([[p.x, p.y, p.z, p.visibility] for p in pose.pose_landmarks[0]], dtype=np.float32)
        # shoulder midpoint + width normalisation (landmarks 11 = left, 12 = right shoulder)
        mid = (pts[11, :2] + pts[12, :2]) / 2.0
        width = float(np.linalg.norm(pts[11, :2] - pts[12, :2]))
        if not np.isfinite(width) or width < 1e-3:
            width = 1.0
        pts[:, 0] = (pts[:, 0] - mid[0]) / width
        pts[:, 1] = (pts[:, 1] - mid[1]) / width
        pts[:, 2] = pts[:, 2] / width
        feat[:POSE_DIM] = pts.reshape(-1)

    present = {"pose": bool(pose.pose_landmarks), "left": False, "right": False}
    if hands.hand_landmarks:
        # mediapipe labels hands from the camera's point of view; sort by wrist x
        ordered = sorted(
            hands.hand_landmarks,
            key=lambda h: float(h[0].x),
        )
        if len(ordered) == 1:
            # single hand: use handedness to place it
            label = hands.handedness[0][0].category_name if hands.handedness else "Right"
            slots = [0] if label == "Left" else [1]
        else:
            slots = [0, 1]
        for slot, hand in zip(slots, ordered):
            pts = np.array([[p.x, p.y, p.z] for p in hand], dtype=np.float32)
            if present["pose"]:
                pts[:, 0] = (pts[:, 0] - mid[0]) / width
                pts[:, 1] = (pts[:, 1] - mid[1]) / width
                pts[:, 2] = pts[:, 2] / width
            off = POSE_DIM + slot * HAND_DIM
            feat[off:off + HAND_DIM] = pts.reshape(-1)
            present["left" if slot == 0 else "right"] = True
    return feat, present


def process_clip(args):
    clip_dir, meta_path, models_dir, n_frames = args
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    frames = sorted(glob.glob(os.path.join(clip_dir, "frame_*.jpg")))
    if not frames:
        return None
    idx = np.linspace(0, len(frames) - 1, min(n_frames, len(frames))).round().astype(int)
    feats, present = [], []
    for i in idx:
        img = cv2.imread(frames[i])
        if img is None:
            continue
        f, p = frame_features(img, models_dir)
        feats.append(f)
        present.append(p)
    if not feats:
        return None
    return {
        "features": np.stack(feats).astype(np.float32),
        "signer": meta.get("signer"),
        "split": meta.get("split"),
        "sign_id": int(meta.get("sign_id")),
        "recording_id": meta.get("recording_id"),
        "source_frames": len(frames),
        "present": present,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="directory holding <signer>/<split>/<sign_id>/<recording>/")
    ap.add_argument("--out", required=True, help="output directory for per-clip .npz files")
    ap.add_argument("--models", default=os.environ.get("SIGNBRIDGE_MP_MODELS", "models"))
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--per-sign", type=int, default=0, help="keep at most N clips per sign id")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    jobs = []
    for meta in sorted(glob.glob(os.path.join(args.root, "*", "*", "*", "*", "frame_000001.json"))):
        clip_dir = os.path.dirname(meta)
        out_path = os.path.join(args.out, os.path.basename(clip_dir) + ".npz")
        if os.path.exists(out_path):
            continue
        jobs.append((clip_dir, meta, args.models, args.frames, out_path))
    if args.per_sign:
        seen: dict[int, int] = {}
        kept = []
        for job in jobs:
            with open(job[1], "r", encoding="utf-8") as fh:
                sid = int(json.load(fh).get("sign_id", -1))
            if seen.get(sid, 0) >= args.per_sign:
                continue
            seen[sid] = seen.get(sid, 0) + 1
            kept.append(job)
        jobs = kept
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"{len(jobs)} clips to process", flush=True)

    from multiprocessing import Pool
    done = 0
    with Pool(args.workers, initializer=lambda m: _landmarkers(m), initargs=(args.models,)) as pool:
        for res, (_, _, _, _, out_path) in zip(
            pool.imap(_run_one, [(j[0], j[1], j[2], j[3]) for j in jobs], chunksize=4), jobs
        ):
            if res is None:
                continue
            np.savez_compressed(
                out_path,
                features=res["features"],
                signer=str(res["signer"]),
                split=str(res["split"]),
                sign_id=res["sign_id"],
                recording_id=str(res["recording_id"]),
                source_frames=res["source_frames"],
            )
            done += 1
            if done % 200 == 0:
                print(f"  {done}/{len(jobs)}", flush=True)
    print(f"done {done}", flush=True)


def _run_one(job):
    clip_dir, meta_path, models_dir, n_frames = job
    try:
        return process_clip((clip_dir, meta_path, models_dir, n_frames))
    except Exception as exc:  # a single bad clip must not kill the shard
        print(f"skip {clip_dir}: {exc}", file=sys.stderr, flush=True)
        return None


if __name__ == "__main__":
    main()
