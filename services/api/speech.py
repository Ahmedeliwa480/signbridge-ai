"""Speech side of the AI core: Arabic speech to text, and Arabic text to speech.

Both directions run on free infrastructure with no API key and no card:

- Speech to text: faster-whisper, running locally on CPU with int8 weights. The model size is
  configurable through SIGNBRIDGE_ASR_MODEL (tiny, base, small, medium, large-v3). The default
  is `small`, which is the largest size that stays usable on a two-core CPU box. Whisper is not
  tuned for Egyptian Arabic dialect, so treat the transcript as a first pass, not a product
  transcript; a dialect-tuned checkpoint can be dropped in by changing the model name.
- Text to speech: edge-tts, which uses the free Microsoft Edge read-aloud endpoint and needs no
  key. ar-EG voices exist, which matters: an Egyptian voice reading Egyptian Arabic is the
  difference between a demo and something a deaf user's conversation partner would accept.

Neither call is imported at module load. The API starts instantly and only pays for the model
when someone actually sends audio.
"""
from __future__ import annotations

import os

DEFAULT_ASR_MODEL = os.environ.get("SIGNBRIDGE_ASR_MODEL", "small")

# Egyptian Arabic voices. Salma and Shakir are the ar-EG pair; the rest are fallbacks.
VOICES = {
    "female": "ar-EG-SalmaNeural",
    "male": "ar-EG-ShakirNeural",
    "female_msa": "ar-SA-ZariyahNeural",
    "male_msa": "ar-SA-HamedNeural",
}

_asr = None
_asr_size = None


def asr_model(size: str | None = None):
    """Load (once) and return the faster-whisper model."""
    global _asr, _asr_size
    size = size or DEFAULT_ASR_MODEL
    if _asr is None or _asr_size != size:
        from faster_whisper import WhisperModel

        _asr = WhisperModel(size, device="cpu", compute_type="int8")
        _asr_size = size
    return _asr


def transcribe(path: str, size: str | None = None, language: str = "ar") -> dict:
    """Arabic audio file to text, with segment timings the client can highlight."""
    model = asr_model(size)
    segments, info = model.transcribe(
        path, language=language, vad_filter=True, beam_size=5, condition_on_previous_text=False
    )
    seg_list = [
        {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
        for s in segments
    ]
    text = " ".join(s["text"] for s in seg_list).strip()
    return {
        "text": text,
        "segments": seg_list,
        "language": info.language,
        "language_probability": round(float(info.language_probability), 3),
        "audio_seconds": round(float(info.duration), 2),
        "model": size or DEFAULT_ASR_MODEL,
    }


async def synthesize(text: str, voice: str = "female", rate: str = "+0%") -> bytes:
    """Arabic text to MP3 bytes using a free ar-EG voice."""
    import edge_tts

    name = VOICES.get(voice, voice)
    communicate = edge_tts.Communicate(text, name, rate=rate)
    audio = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio += chunk["data"]
    if not audio:
        raise RuntimeError("text to speech returned no audio")
    return bytes(audio)
