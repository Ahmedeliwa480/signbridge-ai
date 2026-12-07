"""SignBridge inference API.

Sign to text:
  POST /v1/recognize/landmarks   landmark sequence in, ranked Arabic glosses out
  POST /v1/recognize/video       video upload in, same answer, landmarks extracted here

Speech and text to sign:
  POST /v1/text/gloss            Arabic text in, sign ids and per-word coverage out
  POST /v1/speech/transcribe     Arabic audio in, transcript with segment timings out
  POST /v1/speech/gloss          Arabic audio in, transcript plus the sign ids to play
  POST /v1/speech/say            Arabic text in, Egyptian Arabic MP3 out

The landmark route is what the mobile app will call once MediaPipe runs on the device,
so the model and the client can evolve separately.
"""
from __future__ import annotations

import os
import sys
import tempfile
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from inference import FEAT_DIM, SignRecognizer

# ml/ holds the text-to-gloss module; keep the API importable from a clean clone.
_ML_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "ml"
)
if _ML_DIR not in sys.path:
    sys.path.insert(0, _ML_DIR)

app = FastAPI(title="SignBridge AI", version="0.1.0",
              description="Arabic sign language recognition. Egyptian Sign Language first.")
_recognizer: SignRecognizer | None = None


def recognizer() -> SignRecognizer:
    global _recognizer
    if _recognizer is None:
        _recognizer = SignRecognizer()
    return _recognizer


_glosser = None


def glosser():
    global _glosser
    if _glosser is None:
        from text_to_gloss import Glosser

        _glosser = Glosser()
    return _glosser


def _save_temp(data: bytes, suffix: str) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        return tmp.name


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Arabic text to turn into signs")


class SayRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Arabic text to speak")
    voice: str = Field("female", description="female, male, female_msa, male_msa or a full voice name")
    rate: str = Field("+0%", description="edge-tts rate, e.g. -10% for slower speech")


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
        "model_feature_dim": getattr(rec, "feat_dim", FEAT_DIM),
        "handshape": bool(getattr(rec, "wants_handshape", False)),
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


@app.get("/v1/speech/voices")
def speech_voices():
    from speech import DEFAULT_ASR_MODEL, VOICES

    return {"asr_model": DEFAULT_ASR_MODEL, "voices": VOICES}


@app.post("/v1/text/gloss")
def text_gloss(req: TextRequest):
    return glosser().gloss(req.text)


@app.post("/v1/speech/transcribe")
async def speech_transcribe(file: UploadFile = File(...), model: str | None = None):
    from speech import transcribe

    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    path = _save_temp(await file.read(), suffix)
    try:
        return transcribe(path, size=model)
    except Exception as exc:  # noqa: BLE001 - surface the real reason to the client
        raise HTTPException(422, f"transcription failed: {exc}") from exc
    finally:
        os.unlink(path)


@app.post("/v1/speech/gloss")
async def speech_gloss(file: UploadFile = File(...), model: str | None = None):
    """Speech to signs: transcribe, then map the Arabic transcript onto the sign vocabulary."""
    from speech import transcribe

    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    path = _save_temp(await file.read(), suffix)
    try:
        asr = transcribe(path, size=model)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"transcription failed: {exc}") from exc
    finally:
        os.unlink(path)
    if not asr["text"]:
        raise HTTPException(422, "no speech found in this audio")
    return {"asr": asr, "signs": glosser().gloss(asr["text"])}


@app.post("/v1/speech/say")
async def speech_say(req: SayRequest):
    from speech import synthesize

    try:
        audio = await synthesize(req.text, voice=req.voice, rate=req.rate)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, f"text to speech failed: {exc}") from exc
    return Response(
        content=audio,
        media_type="audio/mpeg",
        headers={"Content-Disposition": 'inline; filename="signbridge.mp3"'},
    )
