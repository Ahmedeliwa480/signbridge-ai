# Ishara

**The product is Ishara.** The repository is called `signbridge-ai` because it was created before the
name existed, and the published recording link (`ahmedeliwa480.github.io/signbridge-ai/record/`) points
at it, so the name stays as plumbing. Read "signbridge-ai" in a URL, a path or a commit message as the
engine repository, not as a second product. Technical identifiers keep the old spelling where changing
them would break something that already exists: the `signbridge-recordings-v1` export format, the
`signbridge-sign-gru` model name, and file paths.

Bidirectional Arabic sign language platform. Egyptian Sign Language first.

Sign to text and voice. Text and speech to sign. A live two-way conversation mode. A Sign
Academy that teaches the language rather than just translating it.

**The app is a separate repository: [`ishara-app`](https://github.com/Ahmedeliwa480/ishara-app)** —
Flutter, web and mobile from one codebase. This repository is the engine: the model, the API, the
data pipeline and the numbers. That one is the client, and it holds the design tokens.

This repository holds the research, the data audit, the model pipeline and the inference
service. Status: the first vertical slice is working end to end on free infrastructure, on
the standard Arabic benchmark. Product UI, app and avatar come after the model and backend,
and their design choices are not made yet.

## What works today

| Layer | State |
|---|---|
| Research and dataset/licence audit | Done, sourced, in `docs/RESEARCH.md` and `docs/DATA_AUDIT.md` |
| Landmark pipeline | Done: MediaPipe pose plus both hands, 258 features per frame, shoulder-normalised |
| Isolated sign model | 502 KArSL-502 signs, trained on signers 01+02: **37.0 percent top-1 / 60.5 percent top-5 on 316 signs from a signer never seen in training** (signer 03), with the handshape feature set below. Same-signer validation reads 98.3 percent, but that is memorisation-prone and is not the claim. See docs/EVAL_SIGNER_INDEPENDENT.md |
| Handshape features | 46 extra numbers per frame on top of the 258 landmarks: finger joint angles relative to the palm, fingertip distances, palm normal, per-hand validity. Worth **7.6 points of top-1** at matched epochs and it took the digit signs off zero. Now the default model; the 258-feature v1 is kept in `models/v1/`. See docs/HANDSHAPE.md |
| ONNX export | Done: 12 KB graph plus a 2.9 MB external weights file, runs on CPU in milliseconds. The API accepts the 258-landmark contract and builds the handshape block itself |
| Inference API | Done: `/health`, `/v1/labels`, `/v1/recognize/landmarks`, `/v1/recognize/video` |
| Arabic speech to text | Done: faster-whisper on CPU, local, no key. `POST /v1/speech/transcribe`. Measured limits in `docs/SPEECH.md` |
| Text to sign input | Done: Arabic normalisation plus dictionary glossing over the 502 signs, with a labelled fuzzy fallback and per-request coverage. `POST /v1/text/gloss` |
| Speech to signs | Done: audio in, transcript plus sign ids out. `POST /v1/speech/gloss` |
| Arabic text to speech | Done: Egyptian Arabic voice (ar-EG), free and keyless. `POST /v1/speech/say` |
| Continuous sentences | Not started. This is the hard research problem; see the roadmap |
| Sentence-level translation | Not started. The gloss step is a dictionary, not a translator: it does not reorder Arabic into sign order |
| Recording page for new signers | Done, plain functional tool, no design: `web/record.html` records the core vocabulary in the browser, checks the landmarks as it goes, and `ml/import_recordings.py` imports it as training clips. See docs/RECORDING.md |
| Mobile app, avatar, design | Not started, deliberately. Options go to the product owner first |

**CI note:** GitHub Actions is currently failing to start runs for this repository with an
internal GitHub error, not a build error. The three test scripts pass locally; details and
evidence are in `CI_STATUS.md`.

## Why it is built in this order

The literature (summarised in `docs/RESEARCH.md`) says isolated sign recognition is a solved
engineering problem, continuous signing sits at 20 to 36 percent word error rate, and
Egyptian has nine words of published recognition work and no corpus. The scarce asset is not
code, it is Egyptian data and the workflow that produces it. So the repository starts with the
data pipeline and the model, and treats the app as a client of a stable API.

## Repository map

```
docs/            research, data audit, licences, architecture, roadmap, model card, speech side, collection protocol
ml/              landmark extraction, training, evaluation, ONNX export
services/api/    FastAPI inference service
models/          exported ONNX model, label list, model metadata
data/labels/     label lists used by training and serving
```

## Run it

Extract landmarks from a frame shard:

```bash
python ml/extract_landmarks.py --root /path/to/shard --out /path/to/pose --frames 8 --workers 2
```

Train and export:

```bash
python ml/train.py --pose-dir /path/to/pose --out-dir artifacts --epochs 18
```

Serve:

```bash
cd services/api && pip install -r requirements.txt
uvicorn app:app --port 8000
curl -s localhost:8000/health
```

Recognise a landmark sequence:

```bash
curl -s -X POST localhost:8000/v1/recognize/landmarks \
  -H 'Content-Type: application/json' \
  -d '{"frames": [[0.0, 0.0, ...]], "top_k": 5}'
```

## Data and licences

Every dataset used or considered, with licence and whether commercial use is allowed, is in
`docs/DATA_AUDIT.md`. The short version: the model here is trained on KArSL-502, which is
free for research and needs written permission for commercial use. Nothing in this repository
redistributes dataset video or frames.

## Credits

KArSL-502 (Sidig, Luqman, Mahmoud, Mohandes, TALLIP 2021) for the data. The 502-entry
Arabic/English label list is taken from the MIT-licensed
[Word-level-Arabic-Sign-language](https://github.com/yousefelkilany/Word-level-Arabic-Sign-language)
project rather than re-typed.
