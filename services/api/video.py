"""Video to landmark sequence, the same features the training pipeline uses.

Shared by the API's /v1/recognize/video route and by the CLI so that training and
serving cannot drift apart.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from inference import FEAT_DIM

POSE_DIM = 33 * 4
HAND_DIM = 21 * 3
MODEL_DIR = os.environ.get("SIGNBRIDGE_MP_MODELS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "models"))

_LM = {}


def _landmarkers(models_dir: str = MODEL_DIR):
    if _LM:
        return _LM
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision

    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=os.path.join(models_dir, "pose_landmarker_lite.task")),
        running_mode=vision.RunningMode.IMAGE, num_poses=1))
    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=os.path.join(models_dir, "hand_landmarker.task")),
        running_mode=vision.RunningMode.IMAGE, num_hands=2))
    _LM["pose"] = pose
    _LM["hand"] = hands
    _LM["mp"] = mp
    return _LM


def frame_features(img_bgr):
    lm = _landmarkers()
    mp = lm["mp"]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    pose = lm["pose"].detect(mp_img)
    hands = lm["hand"].detect(mp_img)

    feat = np.zeros(FEAT_DIM, dtype=np.float32)
    mid = np.zeros(2, dtype=np.float32)
    width = 1.0
    if pose.pose_landmarks:
        pts = np.array([[p.x, p.y, p.z, p.visibility] for p in pose.pose_landmarks[0]], dtype=np.float32)
        mid = (pts[11, :2] + pts[12, :2]) / 2.0
        width = float(np.linalg.norm(pts[11, :2] - pts[12, :2])) or 1.0
        pts[:, 0] = (pts[:, 0] - mid[0]) / width
        pts[:, 1] = (pts[:, 1] - mid[1]) / width
        pts[:, 2] = pts[:, 2] / width
        feat[:POSE_DIM] = pts.reshape(-1)

    if hands.hand_landmarks:
        ordered = sorted(hands.hand_landmarks, key=lambda h: float(h[0].x))
        if len(ordered) == 1:
            label = hands.handedness[0][0].category_name if hands.handedness else "Right"
            slots = [0] if label == "Left" else [1]
        else:
            slots = [0, 1]
        for slot, hand in zip(slots, ordered):
            pts = np.array([[p.x, p.y, p.z] for p in hand], dtype=np.float32)
            pts[:, 0] = (pts[:, 0] - mid[0]) / width
            pts[:, 1] = (pts[:, 1] - mid[1]) / width
            pts[:, 2] = pts[:, 2] / width
            off = POSE_DIM + slot * HAND_DIM
            feat[off:off + HAND_DIM] = pts.reshape(-1)
    return feat


def landmarks_from_video(path: str, n_frames: int = 8) -> list[list[float]]:
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total <= 0:
        cap.release()
        return []
    wanted = set(np.linspace(0, total - 1, min(n_frames, total)).round().astype(int).tolist())
    out, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in wanted:
            out.append(frame_features(frame).tolist())
        idx += 1
    cap.release()
    return out
