# Architecture

## Shape of the system

```
Flutter app (Riverpod)
   |  camera frames / audio                 text / speech
   v                                            ^
FastAPI service  ---------------------------------
   |            |            |            |
   v            v            v            v
landmarks    sign model   Arabic ASR   Arabic TTS
(MediaPipe)   (ONNX)      (Whisper)    (edge-tts)
   |            |            |
   v            v            v
pose store   gloss output  transcript
   |            |
   v            v
           gloss -> Arabic (translation layer)
                 |
                 v
           SiGML / avatar renderer
```

## Why landmarks instead of raw video

1. **Privacy.** The camera stream never leaves the device. Only 258 numbers per frame travel.
2. **Cost.** A pose sequence is about 1 KB per frame against hundreds of KB of video, so the
   free tier of any host can serve it.
3. **Portability.** The same ONNX model runs in the app, in the browser and on the server.
4. **Data efficiency.** Hand and pose landmarks remove background, lighting and clothing
   variation, which is exactly the variation that breaks small sign datasets.

## Layers

**Capture.** Flutter camera plugin, 30 fps, MediaPipe Tasks on device. On device is the
target; the current slice extracts landmarks server side so the model could be trained
before the app exists.

**Features.** 33 pose landmarks (x, y, z, visibility) plus 21 landmarks per hand, normalised
by shoulder midpoint and shoulder width. 258 numbers per frame. Identical code path in
training and serving (`ml/extract_landmarks.py` and `services/api/video.py` implement the same
transform and are kept in sync by a shared contract test).

**Recognition.** v0.3 is a two-layer bidirectional GRU with attention pooling, 502 classes and
306 features per frame (258 landmarks plus 46 handshape numbers), 37.0 percent top-1 and 60.5
percent top-5 on a signer never seen in training (316 signs). The
production target is a pose transformer with a conformer-style encoder, and for continuous
signing the gloss-free pose-to-text decoder described in `RESEARCH.md` (AutoSign shape, Arabic
decoder).

**Translation.** Gloss to Arabic sentence. Not built. Two candidate routes: a small seq2seq
fine-tuned on ArabSign/Isharah annotations (research licence, so research only), or an
LLM prompt layer once the gloss stream is reliable.

**Speech.** Built. faster-whisper (int8, CPU) for Arabic ASR and edge-tts ar-EG voices for
output, both free and keyless, behind `services/api/speech.py`. Arabic text to sign ids is a
normalising dictionary glosser with a labelled fuzzy fallback and per-request coverage
(`ml/text_to_gloss.py`), not a translator. Measured round trip and its limits: `docs/SPEECH.md`.

**Avatar.** SiGML played by JASigning, driven by the Arabic SiGML lexicon. Renders gloss by
gloss. Not a translator, and the product copy has to say so.

## Deployment, free only

- Model training: this repo runs on CPU for slices; full 502-class runs belong on free GPU
  notebooks (Kaggle or Colab, 30 free hours a week).
- API: any free container host, or a phone on the same network during development.
- Demo: static page on GitHub Pages calling the ONNX model in the browser through
  onnxruntime-web. No server bill, no card.
- Storage: pose features only, a few MB per thousand clips. No video is stored.

## Interfaces that must not drift

1. Feature layout (258 dims, order, normalisation) is versioned in `docs/FEATURES.md` and
   asserted by a test that runs the same clip through both implementations.
2. Label mapping: KArSL sign_id 1 to 502 maps to the published Arabic/English label list.
3. Model metadata (`models/model_meta.json`) records which sign ids the model can output, so
   a 65-class model can never silently answer for sign 300.
