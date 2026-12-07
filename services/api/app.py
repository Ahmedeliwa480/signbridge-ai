"""SignBridge inference API.

Two routes carry the product:
  POST /v1/recognize/landmarks   landmark sequence in, ranked Arabic glosses out
  POST /v1/recognize/video       video upload in, same answer, landmarks extracted here

The landmark route is what the mobile app will call once MediaPipe runs on the device,
so the model and the client can evolve separately.
"""
from __future__ import annotations

import os
import tempfile
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from inference import FEAT_DIM, SignRecognizer

app = FastAPI(title="SignBridge AI", version="0.1.0",
              description="Arabic sign language recognition. Egyptian Sign Language first.")
_recognizer: SignRecognizer | None = None


def recognizer() -> SignRecognizer:
    global _recognizer
    if _recognizer is None:
        _recognizer = SignRecognizer()
    return _recognizer


class LandmarkRequest(BaseModel):
    frames: List[List[float]] = Field(..., description=f"T frames of {FEAT_DIM} features")
    top_k: int = Field(5, ge=1, le=20)


@app.get("/health")
def health():
    rec = recognizer()
    return {
        "status": "ok",
        "model": os.path.basename(rec.model_path),
        "classes": len(rec.sign_ids),
        "feature_dim": FEAT_DIM,
        "trained_on": rec.meta.get("trained_on"),
    }


@app.get("/v1/labels")
def labels():
    rec = recognizer()
    return {"count": len(rec.sign_ids),
            "labels": [rec._label(i) for i in range(len(rec.sign_ids))]}


@app.post("/v1/recognize/landmarks")
def recognize_landmarks(req: LandmarkRequest):
    if not req.frames:
        raise HTTPException(400, "frames is empty")
    try:
        return recognizer().recognize(req.frames, top_k=req.top_k)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/v1/recognize/video")
async def recognize_video(file: UploadFile = File(...), top_k: int = 5):
    from video import landmarks_from_video

    suffix = os.path.splitext(file.filename or "clip.mp4")[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        path = tmp.name
    try:
        frames = landmarks_from_video(path)
    finally:
        os.unlink(path)
    if not frames:
        raise HTTPException(422, "no pose or hands found in this video")
    return recognizer().recognize(frames, top_k=top_k)
