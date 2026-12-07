# Speech side of the AI core

Two directions, both free, no API key, no card:

- **Speech to sign.** Arabic audio to text (faster-whisper on CPU), then text to sign ids
  (dictionary glosser over the 502-sign vocabulary). Routes: `POST /v1/speech/transcribe`,
  `POST /v1/speech/gloss`, `POST /v1/text/gloss`.
- **Sign to speech.** The recognition model gives glosses; `POST /v1/speech/say` speaks Arabic
  text back with an Egyptian voice (edge-tts, ar-EG).

There is no UI yet. Everything here is callable over HTTP and tested end to end.

## What is measured

A round trip with no microphone and no human in it: synthesise Arabic with the Egyptian voice,
feed the audio back into the recogniser, gloss the transcript, compare against what was said.

| Said | Heard by the recogniser | Signs matched | Time |
|---|---|---|---|
| أريد تحليل دم | أريد تحليل دمن | sign 101 (fuzzy 0.94) | 4.3 s |
| فحص النظر وميزان حرارة | فحص النظري ومي | sign 103 (fuzzy) | 3.1 s |
| التهاب وتورم وزكام | إلتهاب وتورم وزكام | signs 111, 112, 113 | 3.8 s |

Model: whisper `small`, int8, CPU, two cores. Machine-readable copy: `docs/SPEECH_ROUNDTRIP.json`.

Read that table honestly. It proves the chain works and it shows the two failures that matter:

1. The recogniser is not dialect-tuned. It heard `دمن` for `دم` and it truncated the second
   sentence at `ومي`. Whisper is trained mostly on MSA and its Egyptian Arabic is a first pass.
   A dialect-tuned checkpoint can be dropped in by setting `SIGNBRIDGE_ASR_MODEL`, which is why
   that is an environment variable and not a constant.
2. A truncated transcript costs signs, not just words: when the recogniser stops early, the
   rest of the sentence never reaches the avatar.

## Text to gloss is a dictionary, not a translator

`ml/text_to_gloss.py` normalises Arabic (diacritics, tatweel, alef and hamza forms, ta marbuta,
ya/alef maqsura), then matches the longest phrase it can against the 502 sign labels. Two
labelled match modes:

- `dictionary`: exact match on the normalised form, longest phrase first. Article `ال` and the
  attached prefixes و ب ل ك ف are stripped only when the stem is a real sign.
- `fuzzy`: near-miss at a 0.85 similarity cutoff, reported with its score. It exists because
  the recogniser drops or adds a letter often enough that exact matching throws away words the
  vocabulary has. It is deliberately narrow: `ذهبت إلى المدرسة` returns three unknowns, not
  three confident wrong signs.

What it does not do, and will not pretend to do: reorder Arabic into sign order. Sign languages
are not Arabic word order, and learning the mapping needs parallel sign-language data that does
not exist for Egyptian Sign Language at usable size. The gloss step is a separate module so a
learned model can replace it without touching the API.

Coverage is returned per request (`matched`, `total`, `coverage`, `unknown`). A client should
show the unknown words to the user rather than silently signing nothing.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `SIGNBRIDGE_ASR_MODEL` | `small` | faster-whisper size: tiny, base, small, medium, large-v3 |

Voices available on `POST /v1/speech/say`: `female` (ar-EG-SalmaNeural), `male`
(ar-EG-ShakirNeural), plus MSA fallbacks. `rate` accepts values like `-10%`.

## Cost and network

Speech to text runs locally: no network, no per-minute cost, the model is a one-time download
(small is about 480 MB). Text to speech calls Microsoft's Edge read-aloud endpoint, which is
free and keyless but does need network. If that endpoint is ever blocked or withdrawn, the
fallback is a local Arabic TTS model, which is heavier and worse; that is the trade to make
when it happens, not now.
