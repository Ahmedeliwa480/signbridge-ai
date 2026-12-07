"""API tests for the speech and text routes.

The recognition and gloss routes run anywhere. The two routes that need a model download or
network (speech to text, text to speech) are skipped when their dependency is missing, so CI
stays fast and offline-safe while a developer machine exercises the whole chain.
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "services", "api"))

try:
    from fastapi.testclient import TestClient  # noqa: E402
except Exception as exc:  # pragma: no cover - CI without fastapi
    print(f"skip: fastapi or httpx not installed ({exc})")
    raise SystemExit(0)

from app import app  # noqa: E402


def main():
    client = TestClient(app)

    health = client.get("/health").json()
    assert health["status"] == "ok" and health["classes"] == 502, health

    labels = client.get("/v1/labels").json()
    assert labels["count"] == 502 and len(labels["labels"]) == 502

    voices = client.get("/v1/speech/voices").json()
    assert "female" in voices["voices"] and voices["voices"]["female"].startswith("ar-EG"), voices

    gloss = client.post("/v1/text/gloss", json={"text": "أريد تحليل دم"}).json()
    assert gloss["matched"] == 1 and gloss["unknown"] == ["اريد"], gloss
    assert gloss["glosses"][-1]["sign_id"] == 101

    assert client.post("/v1/text/gloss", json={"text": ""}).status_code == 422

    have_asr = importlib.util.find_spec("faster_whisper") is not None
    have_tts = importlib.util.find_spec("edge_tts") is not None
    if have_asr and have_tts:
        said = client.post("/v1/speech/say", json={"text": "التهاب وتورم وزكام"})
        assert said.status_code == 200 and len(said.content) > 2000, said.status_code
        with open("/tmp/signbridge_roundtrip.mp3", "wb") as fh:
            fh.write(said.content)
        with open("/tmp/signbridge_roundtrip.mp3", "rb") as fh:
            heard = client.post(
                "/v1/speech/gloss", files={"file": ("roundtrip.mp3", fh, "audio/mpeg")}
            )
        assert heard.status_code == 200, heard.text
        body = heard.json()
        assert body["asr"]["text"], body
        assert body["signs"]["matched"] >= 1, body
        print(f"ok: full speech chain, heard {body['asr']['text']!r}, "
              f"coverage {body['signs']['coverage']:.0%}")
    else:
        print("ok: API routes (speech model routes skipped, dependencies not installed)")


if __name__ == "__main__":
    main()
